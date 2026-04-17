#!/usr/bin/env python3
"""
绘制t-SNE图，选择F1最低的10个类别进行可视化
从infer_multimodal_classifier.py生成的JSON文件中读取类别F1分数，然后提取特征进行t-SNE降维

CUDA_VISIBLE_DEVICES=2 python scripts/plottsne.py \
    --inference_json outputs/spe_best/test_results.json \
    --checkpoint outputs/spe_best/best_model.pt \
    --text_features outputs/features_spe_test_new/features.npy \
    --labels_json outputs/features_spe_test_new/labels.json \
    --image_json data/test_without_text.json \
    --num_classes 41 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --batch_size 32 \
    --top_k 10 \
    --output tsne_spe.svg \
    --perplexity 50 \
    --n_iter 5000 \
    --early_exaggeration 20 \
    --learning_rate 500 \
    --device cuda



CUDA_VISIBLE_DEVICES=2 python scripts/plottsne.py \
    --inference_json outputs/tls_best/test_predictions.json \
    --checkpoint outputs/tls_best/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --num_classes 120 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --batch_size 64 \
    --top_k 10 \
    --output tsne_tls.svg \
    --perplexity 30 \
    --n_iter 5000 \
    --early_exaggeration 20 \
    --learning_rate 500 \
    --device cuda


注意：所有数据集路径都应该是测试集的路径
- inference_json: 测试集的推理结果（由infer_multimodal_classifier.py在测试集上生成）
- text_features, labels_json, image_json: 测试集的特征和图像数据

    
"""

import argparse
import json
import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from typing import List, Dict, Tuple
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.multimodal.model import AdaptiveContrastiveFusionModel, FusionConfig
from src.multimodal.dataset import MultimodalTrafficDataset, load_samples
from src.multimodal.train_utils import create_dataloader


def load_inference_results(json_path: str) -> Dict:
    """加载推理结果JSON文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def find_lowest_f1_classes(inference_results: Dict, top_k: int = 10) -> List[Dict]:
    """
    找出F1最低的top_k个类别
    
    Returns:
        类别信息列表，每个元素包含class_id, label, f1等
    """
    per_class_stats = inference_results.get("metrics", {}).get("per_class", [])
    
    if not per_class_stats:
        raise ValueError("No per_class statistics found in inference results")
    
    # 按F1分数排序，取最低的top_k个
    sorted_classes = sorted(per_class_stats, key=lambda x: x.get("f1", 1.0))
    lowest_classes = sorted_classes[:top_k]
    
    print(f"\nFound {len(lowest_classes)} classes with lowest F1 scores:")
    for cls_info in lowest_classes:
        print(f"  Class {cls_info['class_id']} ({cls_info['label']}): F1={cls_info['f1']:.4f}, "
              f"Count={cls_info['count']}, Correct={cls_info['correct']}")
    
    return lowest_classes


def extract_fusion_features(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    selected_class_ids: List[int],
    device: str = "cuda"
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    提取选定类别的融合特征（在分类器之前）
    
    Returns:
        features: 特征矩阵 (N, hidden_dim)
        labels: 标签数组 (N,)
        label_names: 标签名称列表
    """
    model.eval()
    all_features = []
    all_labels = []
    all_label_names = []
    
    # 创建id到label的映射
    id_to_label = {}
    for sample in dataloader.dataset.samples:
        if sample.label_id not in id_to_label:
            id_to_label[sample.label_id] = sample.label_text
    
    # 使用hook在分类器之前捕获融合特征
    features_list = []
    
    def hook_fn(module, input, output):
        # input[0]是分类器的输入，即融合后的特征
        features_list.append(input[0].detach().cpu())
    
    # 注册hook到分类器
    handle = model.classifier.register_forward_hook(hook_fn)
    
    try:
        with torch.no_grad():
            for batch in dataloader:
                labels = batch["label"].to(device)
                inputs = {k: v.to(device) for k, v in batch.items() if k != "label" and k != "index"}
                
                # 前向传播，hook会自动捕获融合特征
                _ = model(inputs)
                
                if features_list:
                    batch_features = features_list[-1]  # 获取最后一个（当前batch的）特征
                    batch_labels = labels.cpu().numpy()
                    
                    # 筛选出选定类别的样本
                    for i, label_id in enumerate(batch_labels):
                        if label_id in selected_class_ids:
                            all_features.append(batch_features[i].numpy())
                            all_labels.append(int(label_id))
                            all_label_names.append(id_to_label.get(int(label_id), f"Class_{label_id}"))
                    
                    # 清空列表，准备下一个batch
                    features_list.clear()
    finally:
        handle.remove()  # 移除hook
    
    if not all_features:
        raise ValueError(f"No samples found for selected classes: {selected_class_ids}")
    
    features_array = np.array(all_features)
    labels_array = np.array(all_labels)
    
    return features_array, labels_array, all_label_names


def plot_tsne(
    features: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    class_info: List[Dict],
    output_path: str = "tsne_lowest_f1.svg",
    perplexity: float = 30.0,
    n_iter: int = 2000,
    early_exaggeration: float = 12.0,
    learning_rate: float = 200.0,
    min_grad_norm: float = 1e-7
):
    """
    绘制t-SNE图
    
    Args:
        features: 特征矩阵
        labels: 标签数组
        label_names: 标签名称列表
        class_info: 类别信息列表
        output_path: 输出路径
        perplexity: t-SNE的perplexity参数
        n_iter: t-SNE迭代次数
    """
    print(f"\nRunning t-SNE on {len(features)} samples...")
    print(f"Feature shape: {features.shape}")
    
    # 步骤1: L2归一化
    # 原因：模型使用跨模态对比学习，在单位超球面上优化余弦距离
    # t-SNE默认使用欧几里得距离，归一化后能让欧氏距离与余弦距离对等
    print("\nStep 1: Applying L2 normalization...")
    features_normalized = normalize(features, norm='l2', axis=1)
    original_norm_range = (np.linalg.norm(features, axis=1).min(), np.linalg.norm(features, axis=1).max())
    normalized_norm_range = (np.linalg.norm(features_normalized, axis=1).min(), np.linalg.norm(features_normalized, axis=1).max())
    print(f"  Original norm range: [{original_norm_range[0]:.4f}, {original_norm_range[1]:.4f}]")
    print(f"  Normalized norm range: [{normalized_norm_range[0]:.4f}, {normalized_norm_range[1]:.4f}]")
    
    # 步骤2: PCA预降维（从512维降到50维）
    # 原因：消除噪声并抑制多重共线性，防止t-SNE在不重要的维度上消耗计算资源
    print("\nStep 2: Applying PCA dimensionality reduction (512 -> 50)...")
    pca = PCA(n_components=50, random_state=42)
    features_pca = pca.fit_transform(features_normalized)
    explained_variance_ratio = pca.explained_variance_ratio_.sum()
    print(f"  PCA explained variance ratio: {explained_variance_ratio:.4f} ({explained_variance_ratio*100:.2f}%)")
    print(f"  Feature shape after PCA: {features_pca.shape}")
    
    # 步骤3: 运行t-SNE（使用PCA降维后的特征）
    print("\nStep 3: Running t-SNE on PCA-reduced features...")
    # 根据样本数量调整perplexity（不能大于样本数-1）
    n_samples = len(features_pca)
    adjusted_perplexity = min(perplexity, n_samples - 1)
    if adjusted_perplexity < perplexity:
        print(f"  Warning: Adjusted perplexity from {perplexity} to {adjusted_perplexity} (max is n_samples-1={n_samples-1})")
    
    # 构建t-SNE参数
    tsne_params = {
        "n_components": 2,
        "perplexity": adjusted_perplexity,
        "early_exaggeration": early_exaggeration,
        "learning_rate": learning_rate,
        "min_grad_norm": min_grad_norm,
        "random_state": 42,
        "verbose": 1,
    }
    
    # 添加迭代次数参数（新版本用max_iter，旧版本用n_iter）
    try:
        tsne_params["max_iter"] = n_iter
        tsne = TSNE(**tsne_params)
    except TypeError:
        # 旧版本可能使用n_iter，且可能不支持某些参数
        tsne_params.pop("min_grad_norm", None)  # 旧版本可能不支持
        tsne_params["n_iter"] = n_iter
        tsne = TSNE(**tsne_params)
    features_2d = tsne.fit_transform(features_pca)  # 使用PCA降维后的特征
    
    # 创建类别ID到类别信息的映射
    class_id_to_info = {cls["class_id"]: cls for cls in class_info}
    
    # 获取唯一的类别ID和对应的标签名称
    unique_labels = np.unique(labels)
    unique_label_names = [class_id_to_info[int(label_id)]["label"] for label_id in unique_labels]
    
    # 创建颜色映射
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    label_to_color = {int(label_id): colors[i] for i, label_id in enumerate(unique_labels)}
    
    # 绘制图形
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # 为每个类别绘制散点
    for label_id in unique_labels:
        mask = labels == label_id
        label_name = class_id_to_info[int(label_id)]["label"]
        f1_score = class_id_to_info[int(label_id)]["f1"]
        color = label_to_color[int(label_id)]
        
        ax.scatter(
            features_2d[mask, 0],
            features_2d[mask, 1],
            c=[color],
            label=f"{label_name} (F1={f1_score:.3f})",
            alpha=0.6,
            s=50,
            edgecolors='black',
            linewidths=0.5
        )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=14, fontweight='bold')
    ax.set_ylabel('t-SNE Dimension 2', fontsize=14, fontweight='bold')
    ax.set_title('t-SNE Visualization: 10 Classes with Lowest F1 Scores', fontsize=16, fontweight='bold')
    ax.legend(loc='best', fontsize=10, framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存为矢量图
    if not output_path.endswith('.svg') and not output_path.endswith('.pdf'):
        output_path = output_path.rsplit('.', 1)[0] + '.svg'
    
    plt.savefig(output_path, format='svg', bbox_inches='tight', dpi=300)
    print(f"\nt-SNE plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="绘制F1最低的10个类别的t-SNE图")
    parser.add_argument(
        "--inference_json",
        type=str,
        required=True,
        help="测试集推理结果JSON文件路径（由infer_multimodal_classifier.py在测试集上生成）"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="模型checkpoint路径"
    )
    parser.add_argument(
        "--text_features",
        type=str,
        required=True,
        help="文本特征文件路径（.npy）"
    )
    parser.add_argument(
        "--labels_json",
        type=str,
        required=True,
        help="标签JSON文件路径"
    )
    parser.add_argument(
        "--image_json",
        type=str,
        required=True,
        help="图像JSON文件路径"
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        required=True,
        help="类别总数"
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=512,
        help="模型隐藏维度"
    )
    parser.add_argument(
        "--num_heads",
        type=int,
        default=8,
        help="注意力头数"
    )
    parser.add_argument(
        "--num_fusion_layers",
        type=int,
        default=4,
        help="融合层数"
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="Dropout率"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.07,
        help="对比学习温度"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="批次大小"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=10,
        help="选择F1最低的类别数量（默认10）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="tsne_lowest_f1.svg",
        help="输出图片路径"
    )
    parser.add_argument(
        "--perplexity",
        type=float,
        default=30.0,
        help="t-SNE perplexity参数（建议范围：5-50，样本少时用较小值，样本多时用较大值）"
    )
    parser.add_argument(
        "--n_iter",
        type=int,
        default=2000,
        help="t-SNE迭代次数（建议1000-5000，更多迭代可能得到更好结果但更慢）"
    )
    parser.add_argument(
        "--early_exaggeration",
        type=float,
        default=12.0,
        help="t-SNE早期放大因子（建议12-50，增大可让类别分离更明显）"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=200.0,
        help="t-SNE学习率（建议200-1000，auto表示自动选择）"
    )
    parser.add_argument(
        "--min_grad_norm",
        type=float,
        default=1e-7,
        help="t-SNE最小梯度范数（收敛阈值，默认1e-7）"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="设备"
    )
    
    args = parser.parse_args()
    
    # 1. 加载推理结果
    print(f"Loading inference results from {args.inference_json}...")
    inference_results = load_inference_results(args.inference_json)
    
    # 2. 找出F1最低的类别
    lowest_classes = find_lowest_f1_classes(inference_results, top_k=args.top_k)
    selected_class_ids = [cls["class_id"] for cls in lowest_classes]
    
    # 3. 加载模型
    print(f"\nLoading model from {args.checkpoint}...")
    # 需要先确定text_input_dim，从特征文件中读取
    text_features_sample = np.load(args.text_features)
    text_input_dim = text_features_sample.shape[1] if len(text_features_sample.shape) > 1 else text_features_sample.shape[0]
    
    model_config = FusionConfig(
        text_input_dim=text_input_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_fusion_layers=args.num_fusion_layers,
        dropout=args.dropout,
        contrastive_temperature=args.temperature,  # 使用contrastive_temperature而不是temperature
        num_classes=args.num_classes,  # num_classes应该在FusionConfig中设置
    )
    model = AdaptiveContrastiveFusionModel(config=model_config)  # 只传入config参数
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(args.device)
    model.eval()
    
    # 4. 加载数据集
    print(f"\nLoading dataset...")
    samples, label_to_id = load_samples(args.text_features, args.labels_json, args.image_json)
    dataset = MultimodalTrafficDataset(samples)
    dataloader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False)
    
    # 5. 提取选定类别的融合特征
    print(f"\nExtracting fusion features for selected classes...")
    features, labels, label_names = extract_fusion_features(
        model, dataloader, selected_class_ids, args.device
    )
    
    print(f"Extracted {len(features)} samples from {len(selected_class_ids)} classes")
    
    # 6. 绘制t-SNE图
    plot_tsne(
        features, labels, label_names, lowest_classes,
        args.output, args.perplexity, args.n_iter,
        args.early_exaggeration, args.learning_rate, args.min_grad_norm
    )


if __name__ == "__main__":
    main()

