#!/usr/bin/env python3
"""
为所有checkpoint重新计算F1分数并更新checkpoint文件
"""

import argparse
import os
import glob
import torch
import json
from pathlib import Path
from typing import Dict, List

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.multimodal.model import AdaptiveContrastiveFusionModel, FusionConfig
from src.multimodal.dataset import MultimodalTrafficDataset, load_samples
from src.multimodal.train_utils import create_dataloader
from scripts.infer_multimodal_classifier import compute_classification_metrics


def compute_f1_for_checkpoint(
    checkpoint_path: str,
    val_loader: torch.utils.data.DataLoader,
    model_config: FusionConfig,
    num_classes: int,
    device: str = "cuda"
) -> float:
    """为单个checkpoint计算F1分数"""
    # 加载模型
    model = AdaptiveContrastiveFusionModel(config=model_config, num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 加载模型权重
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        # 如果checkpoint只包含state_dict
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # 收集所有预测和标签
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in val_loader:
            labels = batch["label"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "label"}
            outputs = model({**inputs, "label": labels})
            logits = outputs["logits"]
            preds = logits.argmax(dim=-1).cpu().numpy()
            labels_np = labels.cpu().numpy()
            
            all_preds.extend(preds.tolist())
            all_labels.extend(labels_np.tolist())
    
    # 计算F1
    metrics = compute_classification_metrics(all_preds, all_labels, num_classes)
    return metrics["f1"]


def update_checkpoints_with_f1(
    checkpoint_dir: str,
    text_features_path: str,
    labels_json_path: str,
    image_json_path: str,
    model_config: FusionConfig,
    num_classes: int,
    device: str = "cuda",
    batch_size: int = 64
):
    """为所有checkpoint计算并更新F1分数"""
    # 加载验证数据集
    samples, label_to_id = load_samples(text_features_path, labels_json_path, image_json_path)
    num_classes_actual = len(label_to_id)
    if num_classes_actual != num_classes:
        print(f"Warning: num_classes mismatch. Using actual: {num_classes_actual}")
        num_classes = num_classes_actual
    
    dataset = MultimodalTrafficDataset(samples)
    val_loader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
    
    # 获取所有checkpoint文件
    checkpoint_pattern = os.path.join(checkpoint_dir, "checkpoint_epoch_*.pt")
    checkpoint_files = sorted(glob.glob(checkpoint_pattern), key=lambda x: int(x.split("_")[-1].split(".")[0]))
    
    print(f"Found {len(checkpoint_files)} checkpoints to process")
    
    for i, checkpoint_path in enumerate(checkpoint_files, 1):
        try:
            epoch = int(checkpoint_path.split("_")[-1].split(".")[0])
            print(f"[{i}/{len(checkpoint_files)}] Processing epoch {epoch}...", end=" ", flush=True)
            
            # 计算F1
            f1 = compute_f1_for_checkpoint(checkpoint_path, val_loader, model_config, num_classes, device)
            
            # 更新checkpoint文件
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            checkpoint["val_f1"] = f1
            
            # 保存更新后的checkpoint
            torch.save(checkpoint, checkpoint_path)
            print(f"F1: {f1:.4f}")
            
        except Exception as e:
            print(f"Error: {e}")
            continue
    
    print("\nDone! All checkpoints have been updated with F1 scores.")


def main():
    parser = argparse.ArgumentParser(description="为所有checkpoint重新计算F1分数")
    parser.add_argument("--checkpoint_dir", type=str, required=True, help="包含checkpoint文件的目录")
    parser.add_argument("--text_features", type=str, required=True, help="验证集文本特征路径")
    parser.add_argument("--labels_json", type=str, required=True, help="验证集标签JSON路径")
    parser.add_argument("--image_json", type=str, required=True, help="验证集图像JSON路径")
    parser.add_argument("--hidden_dim", type=int, default=512, help="模型隐藏维度")
    parser.add_argument("--num_heads", type=int, default=8, help="注意力头数")
    parser.add_argument("--num_fusion_layers", type=int, default=4, help="融合层数")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout率")
    parser.add_argument("--temperature", type=float, default=0.07, help="对比学习温度")
    parser.add_argument("--num_classes", type=int, required=True, help="类别数量")
    parser.add_argument("--batch_size", type=int, default=64, help="批次大小")
    parser.add_argument("--device", type=str, default="cuda", help="设备")
    
    args = parser.parse_args()
    
    # 创建模型配置
    model_config = FusionConfig(
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        num_fusion_layers=args.num_fusion_layers,
        dropout=args.dropout,
        temperature=args.temperature,
    )
    
    # 更新checkpoints
    update_checkpoints_with_f1(
        checkpoint_dir=args.checkpoint_dir,
        text_features_path=args.text_features,
        labels_json_path=args.labels_json,
        image_json_path=args.image_json,
        model_config=model_config,
        num_classes=args.num_classes,
        device=args.device,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()

