# ACLE-MFN 多模态分类工作流指南

本文档对应建议的论文结构，并给出完整的训练与推理命令。

## 1. 引言 & 研究背景
- **任务**：基于文本+图像（灰度化流量图）进行网络流量分类。
- **挑战**：单模态模型难以捕捉完整上下文，多模态融合和模态对齐成为关键。
- **贡献**：提出 Adaptive Contrastive Learning Enhanced Multimodal Fusion Network（ACLE-MFN），具备自适应模态权重、跨模态注意力和对比学习增强特性。

## 2. 相关工作
论文撰写时可参考：
- 流量分类：基于 LLM 的语义表示、流量图像化方法。
- 多模态融合：注意力机制、门控融合。
- 对比学习：InfoNCE、多模态对比损失。

## 3. 方法
### 3.1 整体架构
1. 文本特征：由微调后的 LLM（已通过 `scripts/extract_features.py` 抽取 hidden states）。
2. 图像特征：轻量 CNN 从 40×40 灰度图提取表示。
3. 跨模态注意力：双向 cross-attention 捕获文本/图像交互。
4. 自适应融合：门控网络动态调整模态权重。
5. 对比学习 + 对齐损失：保证模态语义一致性、提升鲁棒性。
6. 分类头输出最终类别。

### 3.2 特征提取
- **文本**：先运行 `scripts/extract_features.py`（详见 `scripts/RUN_EXTRACT_FEATURES.md`）。脚本仅对 system/user 提示 token 的隐藏状态做平均池化，排除助手回复，确保无标签泄露。
- **图像**：由 `src/multimodal/dataset.py` 在训练时按路径加载，并交给轻量 CNN 编码。

### 3.3 跨模态注意力
- `AdaptiveContrastiveFusionModel` 中的 `nn.MultiheadAttention` 模块实现，分别以文本向量为 Query、图像向量为 Key/Value（反之亦然）。

### 3.4 自适应融合层（核心创新点）
- 将文本和图像的增强特征拼接后输入门控网络，输出两维权重 `(α, β)`。
- 融合特征 `F = α·Text + β·Image`，实现样本级自适应模态权重。

### 3.5 对比学习与对齐损失（创新）
- **对比损失**：InfoNCE 风格，推动同一样本的文本/图像特征相似、不同样本拉远。
- **对齐损失（可选）**：MSE，将模态投影对齐。
- 组合损失：`L = L_cls + λ1·L_contrast + λ2·L_align`。

## 4. 实验
### 4.1 数据集与预处理
1. **划分数据集**：在运行特征提取前，将原始数据划分为 train/val/test（推荐 8/1/1）。
2. **文本特征提取**：
   ```bash
   python scripts/extract_features.py \
       --model_name_or_path <base_or_finetuned_model> \
       --adapter_name_or_path <lora_adapter_dir> \
       --dataset train_without_images \
       --dataset_dir data \
       --output_dir outputs/features \
       --per_device_eval_batch_size 4
   ```
   输出：`outputs/features/features.npy`, `labels.json`。
3. **图像数据**：`data/train_without_text.json` 中 `images` 字段指向灰度图路径。

### 4.2 训练 ACLE-MFN
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features/features.npy \
    --labels_json outputs/features/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/multimodal \
    --batch_size 32 \
    --epochs 60 \
    --learning_rate 3e-4 \
    --lr_scheduler warmup_cosine \
    --warmup_epochs 5 \
    --min_lr 1e-6 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.0 \
    --use_amp
```

#### 学习率调度器参数说明
- `--lr_scheduler`: 调度器类型
  - `warmup_cosine` (推荐): Warmup + Cosine Annealing，适合大多数场景
  - `cosine`: 仅 Cosine Annealing，无 warmup
  - `none`: 固定学习率，不使用调度器
- `--warmup_epochs`: Warmup 轮数（仅 `warmup_cosine` 有效），推荐 5-10 epochs
- `--min_lr`: 最小学习率（Cosine 衰减的下界），推荐 `1e-6` 或 `1e-7`
- `--learning_rate`: **基础学习率（最大学习率）**，调度器会从此值开始

#### 推荐的初始学习率
根据数据集和模型规模：
- **小数据集（<10K 样本）**: `1e-4` 到 `3e-4`
- **中等数据集（10K-100K）**: `3e-4` 到 `5e-4`
- **大数据集（>100K）**: `5e-4` 到 `1e-3`
- **使用 ResNet18 预训练权重**: 建议 `1e-4` 到 `3e-4`（微调预训练模型）
- **从头训练**: 可以尝试 `3e-4` 到 `5e-4`

#### 其他可选参数
- `--image_root`: 若图片路径为相对路径，指定根目录。
- `--test_ratio` / `--val_ratio`: 控制划分比例。
- `--resume`: 断点续训。
- `--use_class_weights`: 启用类别权重平衡（适用于不平衡数据集）

### 4.3 对比实验建议
- **单模态文本**：`scripts/train_text_classifier.py`
  ```bash
  python scripts/train_text_classifier.py \
      --text_features outputs/multimodal_tls/features.npy \
      --labels_json outputs/multimodal_tls/labels.json \
      --output_dir outputs/text_only_tls \
      --batch_size 32 \
      --epochs 60 \
      --learning_rate 3e-4 \
      --val_ratio 0.1 \
      --skip_test_split
  ```
- **单模态图像**：`scripts/train_image_classifier.py`
  ```bash
  python scripts/train_image_classifier.py \
      --text_features outputs/features_1/features.npy \
      --labels_json outputs/features_1/labels.json \
      --image_json data/train_without_text.json \
      --output_dir outputs/image_only \
      --batch_size 32 \
      --epochs 60 \
      --learning_rate 3e-4 \
      --val_ratio 0.1 \
      --skip_test_split
  ```
- **多模态主干**：`scripts/train_multimodal_classifier.py`（见 4.2），搭配 `scripts/infer_multimodal_classifier.py` 输出测试集 Acc / Precision / Recall / F1。
- 可扩展的消融：关掉跨模态注意力、移除门控、仅拼接特征、关闭对比损失/对齐损失等。

### 4.4 推理命令（单模态）
- 文本：
  ```bash
  python scripts/infer_text_classifier.py \
      --checkpoint outputs/text_only_tls/best_model.pt \
      --text_features outputs/multimodal_tls/features.npy \
      --labels_json outputs/multimodal_tls/labels.json \
      --batch_size 32 \
      --device cuda \
      --output outputs/text_only_tls/test_predictions.json
  ```
- 图像：
  ```bash
  python scripts/infer_image_classifier.py \
      --checkpoint outputs/image_only/best_model.pt \
      --text_features outputs/features_1_test/features.npy \
      --labels_json outputs/features_1_test/labels.json \
      --image_json data/test_without_text.json \
      --batch_size 32 \
      --device cuda \
      --output outputs/image_only/test_predictions.json
  ```


### 4.4 可视化分析
- 自适应权重 `(α, β)` 的分布图。
- t-SNE / UMAP 显示对比学习前后的特征分布。
- 注意力热力图：跨模态注意力权重。

## 5. 推理与分类
- 训练结束后，最佳模型位于 `outputs/multimodal/best_model.pt`。
- 运行测试评估：训练脚本末尾已自动在测试集上评估并保存指标 `metrics.json`。
- 若要在新样本上分类：
  1. 对文本部分使用同样的 `extract_features.py` 生成 hidden states。
  2. 构建一个小的推理脚本，加载 `best_model.pt`，喂入文本向量+图像，取 `torch.softmax` 输出的概率最大类别。

## 6. 注意事项
- 训练前确保文本与图像样本顺序严格对应。
- `labels.json` 中 `labels` 字段需与 `train_without_text.json` 的记录一一对应。
- GPU 推荐 ≥8GB；若资源有限，调低 batch size。
- 通过 `tensorboard --logdir outputs/multimodal/runs` 查看训练曲线。

## 7. 论文撰写提示
- **贡献总结**：强调自适应融合、对比学习、跨模态注意力三点。
- **实验部分**：突出对比实验与消融实验，给出显著的性能提升证明方法有效。
- **未来工作**：可提到扩展到更多模态、改进图像编码器或引入图神经网络等方向。


python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_no_tls/best_model.pt \
    --text_features outputs/features_spe_test_no_tls/features.npy \
    --labels_json outputs/features_spe_test_no_tls/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --device cuda \
    --output outputs/spe_no_tls/test_predictions.json


tls数据集最佳参数
python scripts/train_multimodal_classifier.py \
    --text_features outputs/feature_tls_train_no_tls/features.npy \
    --labels_json outputs/feature_tls_train_no_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_no_tls\
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```


python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_new/best_model.pt \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --device cuda \
    --output outputs/spe_new/test_results.json



python scripts/infer_image_classifier.py \
    --checkpoint outputs/image_only/best_model.pt \
    --text_features outputs/features_test/features.npy \
    --labels_json outputs/features_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --image_size 64 \
    --output outputs/image_only/test_predictions.json

    python scripts/infer_text_classifier.py \
    --checkpoint outputs/text_only/best_model.pt \
    --text_features outputs/features_test/features.npy \
    --labels_json outputs/features_test/labels.json \
    --batch_size 32 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --output outputs/text_only/test_predictions.json





SPE数据集最佳参数
    python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_new \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```


    tls数据集最佳参数
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_huatu\
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

### 小样本实验训练脚本

#### SPE数据集小样本实验（10%、30%、50%）

```bash
# SPE数据集 - 10%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_1\
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.01

# SPE数据集 - 30%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_30 \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.3

# SPE数据集 - 50%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_50 \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.5
```

python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_1/1pct/best_model.pt \
    --text_features outputs/features_spe_test_new/features.npy \
    --labels_json outputs/features_spe_test_new/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --device cuda \
    --output outputs/spe_1/1pct/test_predictions.json

#### TLS数据集小样本实验（10%、30%、50%）

```bash
# TLS数据集 - 10%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_1 \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.01

# TLS数据集 - 30%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_30 \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.3

# TLS数据集 - 50%小样本实验
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_50 \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split \
    --few_shot_ratio 0.5
```

```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_1/1pct/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_1/1pct/test_predictions.json
```

**注意：**
- 小样本实验会自动按类别平均抽取数据（分层采样）
- 验证集会从采样后的数据中划分（例如，如果使用10%采样，验证集是从这10%的数据中划分的）
- 输出目录会自动添加比例后缀（如 `outputs/spe_new/10pct`、`outputs/spe_new/30pct`、`outputs/spe_new/50pct`）
- 测试集使用单独的推理脚本进行评估，不在此训练脚本中处理

## 8. 消融实验（Ablation Study）

基于上述最佳参数，以下是各模块的消融实验命令。消融实验通过参数开关控制各个模块的开启/关闭。

### 消融实验设计说明

**问题分析**：
- 单模态准确率不高，多模态融合后准确率提升很多
- 但消融融合组件时效果不明显，说明组件之间有冗余或互补关系

**推荐方案：从简单到复杂的渐进式消融**
- 从最简单的融合方式开始，逐步添加组件
- 这样可以更清晰地看到每个组件的增量贡献
- 比"移除某个组件"的方式更能体现各组件的价值

**消融实验层次**（从简单到复杂）：
1. **基础融合**：仅concat-MLP（无跨模态注意力，无门控，无对比学习）
2. **+跨模态注意力**：添加跨模态注意力层
3. **+自适应门控**：添加自适应门控网络
4. **+对比学习对齐**：添加对比学习和对齐损失
5. **完整模型**：所有组件

### 8.1 TLS数据集消融实验（渐进式消融：从简单到复杂）

#### 消融0：基础融合（仅concat-MLP，最简版本）
这是最简单的多模态融合方式，作为baseline对比。
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/baseline_concat \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.1 \
    --disable_adaptive_gating \
    --use_amp \
    --skip_test_split
```



#### Baseline（完整模型，所有组件）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/baseline \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```




```
#### Baseline（完整模型）推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/baseline/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/baseline/test_predictions.json
```


#### 消融1-增强：无跨模态注意力+无对比学习对齐（更彻底的消融）
移除跨模态注意力时，同时移除对比学习和对齐损失，因为跨模态注意力有助于模态对齐。
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/no_cross_attn_no_align \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```
#### 消融1-增强推理：无跨模态注意力+无对比学习对齐
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_cross_attn_no_align/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/tls_ablation/no_cross_attn_no_align/test_predictions.json
```

#### 消融2：无自适应门控（使用固定权重0.5,0.5）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/no_adaptive_gating \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --use_amp \
    --skip_test_split
```

#### 消融2-增强：无自适应门控+无对比学习对齐（更彻底的消融）
移除自适应门控时，同时移除对比学习和对齐损失，因为自适应门控可能对模态对齐有帮助。
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/no_adaptive_gating_no_align \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.1 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --use_amp \
    --skip_test_split
```

#### 消融3：仅concat融合（无门控）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/concat_only \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --disable_adaptive_gating \
    --use_amp \
    --skip_test_split
```

#### 消融6：无对比学习+无对齐损失
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_ablation/no_contrastive_no_align \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

### 8.2 SPE数据集消融实验

#### Baseline（完整模型）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe_train_new/features.npy \
    --labels_json outputs/features_spe_train_new/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_huatu \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融1：无跨模态注意力（num_fusion_layers=0）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_cross_attn \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融1-增强：无跨模态注意力+无对比学习对齐（更彻底的消融）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_cross_attn_no_align \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.0 \
    --use_amp \
    --skip_test_split
```

#### 消融1-增强推理：无跨模态注意力+无对比学习对齐
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_cross_attn_no_align/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/spe_ablation/no_cross_attn_no_align/test_predictions.json
```

#### 消融2：无自适应门控（使用固定权重0.5,0.5）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_adaptive_gating \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --use_amp \
    --skip_test_split
```

#### 消融2-增强：无自适应门控+无对比学习对齐（更彻底的消融）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_adaptive_gating_no_align \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.0 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --use_amp \
    --skip_test_split
```

#### 消融3：仅concat融合（无门控）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/concat_only \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --disable_adaptive_gating \
    --use_amp \
    --skip_test_split
```

#### 消融4：无对比学习损失（lambda_contrastive=0）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_contrastive \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融5：无对齐损失（lambda_align=0）
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_align \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.0 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融6：无对比学习+无对齐损失
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/no_contrastive_no_align \
    --batch_size 32 \
    --epochs 70 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --label_smoothing 0.0 \
    --use_amp \
    --skip_test_split
```

#### 消融7：融合层数=1
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/fusion_layers_1 \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 1 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融8：融合层数=3
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/fusion_layers_3 \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 3 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

#### 消融9：融合层数=4
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_ablation/fusion_layers_4 \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --label_smoothing 0.1 \
    --use_amp \
    --skip_test_split
```

### 8.3 TLS数据集消融实验推理脚本

#### Baseline推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/baseline/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/baseline/test_predictions.json
```

#### 消融1：无跨模态注意力推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_cross_attn/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/no_cross_attn/test_predictions.json
```

#### 消融2：无自适应门控推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_adaptive_gating/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --device cuda \
    --output outputs/tls_ablation/no_adaptive_gating/test_predictions.json
```

#### 消融2-增强推理：无自适应门控+无对比学习对齐
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_adaptive_gating_no_align/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --device cuda \
    --output outputs/tls_ablation/no_adaptive_gating_no_align/test_predictions.json
```

#### 消融3：仅concat融合推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/concat_only/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --disable_adaptive_gating \
    --device cuda \
    --output outputs/tls_ablation/concat_only/test_predictions.json
```

#### 消融4：无对比学习损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_contrastive/best_model.pt \
    --text_features outputs/feature_tls_test_no_tls/features.npy \
    --labels_json outputs/feature_tls_test_no_tls/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/no_contrastive/test_predictions.json
```

#### 消融5：无对齐损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_align/best_model.pt \
    --text_features outputs/feature_tls_test_no_tls/features.npy \
    --labels_json outputs/feature_tls_test_no_tls/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/tls_ablation/no_align/test_predictions.json
```

#### 消融6：无对比学习+无对齐损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/no_contrastive_no_align/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/tls_ablation/no_contrastive_no_align/test_predictions.json
```

#### 消融7：融合层数=1推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/fusion_layers_1/best_model.pt \
    --text_features outputs/feature_tls_test_no_tls/features.npy \
    --labels_json outputs/feature_tls_test_no_tls/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 1 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/fusion_layers_1/test_predictions.json
```

#### 消融8：融合层数=2推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/fusion_layers_2/best_model.pt \
    --text_features outputs/feature_tls_test_no_tls/features.npy \
    --labels_json outputs/feature_tls_test_no_tls/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/fusion_layers_2/test_predictions.json
```

#### 消融9：融合层数=3推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/tls_ablation/fusion_layers_3/best_model.pt \
    --text_features outputs/feature_tls_test_no_tls/features.npy \
    --labels_json outputs/feature_tls_test_no_tls/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 3 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.2 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/tls_ablation/fusion_layers_3/test_predictions.json
```

### 8.4 SPE数据集消融实验推理脚本

#### Baseline推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/baseline/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/baseline/test_predictions.json
```

#### 消融1：无跨模态注意力推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_cross_attn/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 0 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/no_cross_attn/test_predictions.json
```

#### 消融2：无自适应门控推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_adaptive_gating/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --device cuda \
    --output outputs/spe_ablation/no_adaptive_gating/test_predictions.json
```

#### 消融2-增强推理：无自适应门控+无对比学习对齐
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_adaptive_gating_no_align/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --use_fixed_weights \
    --fixed_alpha 0.5 \
    --fixed_beta 0.5 \
    --device cuda \
    --output outputs/spe_ablation/no_adaptive_gating_no_align/test_predictions.json
```

#### 消融3：仅concat融合推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/concat_only/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --disable_adaptive_gating \
    --device cuda \
    --output outputs/spe_ablation/concat_only/test_predictions.json
```

#### 消融4：无对比学习损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_contrastive/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/no_contrastive/test_predictions.json
```

#### 消融5：无对齐损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_align/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/spe_ablation/no_align/test_predictions.json
```

#### 消融6：无对比学习+无对齐损失推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/no_contrastive_no_align/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 2 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.0 \
    --lambda_align 0.0 \
    --device cuda \
    --output outputs/spe_ablation/no_contrastive_no_align/test_predictions.json
```

#### 消融7：融合层数=1推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/fusion_layers_1/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 1 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/fusion_layers_1/test_predictions.json
```

#### 消融8：融合层数=3推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/fusion_layers_3/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 3 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/fusion_layers_3/test_predictions.json
```

#### 消融9：融合层数=4推理
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/spe_ablation/fusion_layers_4/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --hidden_dim 512 \
    --num_heads 8 \
    --num_fusion_layers 4 \
    --dropout 0.1 \
    --temperature 0.07 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    --device cuda \
    --output outputs/spe_ablation/fusion_layers_4/test_predictions.json
```

### 8.5 消融实验参数说明

- `--num_fusion_layers 0`: 禁用跨模态注意力层，仅使用独立的文本和图像特征
- `--disable_adaptive_gating`: 禁用自适应门控网络，使用concat-MLP融合
- `--use_fixed_weights`: 使用固定权重融合（需配合`--fixed_alpha`和`--fixed_beta`）
- `--lambda_contrastive 0.0`: 禁用对比学习损失
- `--lambda_align 0.0`: 禁用对齐损失
- **注意**：推理时的所有超参数必须与训练时完全一致，否则模型加载会失败或结果不正确

## 9. 单模态训练和推理脚本

### 9.1 TLS数据集单模态训练

#### 文本单模态训练
```bash
python scripts/train_text_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --output_dir outputs/tls_text_only \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --val_ratio 0.1 \
    --use_amp \
    --skip_test_split
```

#### 图像单模态训练
```bash
python scripts/train_image_classifier.py \
    --text_features outputs/multimodal_tls/features.npy \
    --labels_json outputs/multimodal_tls/labels.json \
    --image_json data/dataset_TLS_train_notext.json \
    --output_dir outputs/tls_image_only \
    --batch_size 64 \
    --epochs 80 \
    --hidden_dim 512 \
    --dropout 0.1 \
    --learning_rate 1e-4 \
    --weight_decay 5e-4 \
    --val_ratio 0.1 \
    --use_amp \
    --skip_test_split
```

### 9.2 TLS数据集单模态推理

#### 文本单模态推理
```bash
python scripts/infer_text_classifier.py \
    --checkpoint outputs/tls_text_only/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --batch_size 64 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --output outputs/tls_text_only/test_predictions.json
```

#### 图像单模态推理
```bash
python scripts/infer_image_classifier.py \
    --checkpoint outputs/tls_image_only/best_model.pt \
    --text_features outputs/multimodal_tls_test/features.npy \
    --labels_json outputs/multimodal_tls_test/labels.json \
    --image_json data/dataset_TLS_test_notext.json \
    --batch_size 64 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --image_size 64 \
    --output outputs/tls_image_only/test_predictions.json
```

### 9.3 SPE数据集单模态训练

#### 文本单模态训练
```bash
python scripts/train_text_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --output_dir outputs/spe_text_only_old \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --dropout 0.1 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --val_ratio 0.1 \
    --use_amp \
    --skip_test_split
```

#### 图像单模态训练
```bash
python scripts/train_image_classifier.py \
    --text_features outputs/features_spe/features.npy \
    --labels_json outputs/features_spe/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/spe_image_only \
    --batch_size 32 \
    --epochs 80 \
    --hidden_dim 512 \
    --dropout 0.1 \
    --learning_rate 3e-4 \
    --weight_decay 1e-4 \
    --val_ratio 0.1 \
    --use_amp \
    --skip_test_split
```

### 9.4 SPE数据集单模态推理

#### 文本单模态推理
```bash
python scripts/infer_text_classifier.py \
    --checkpoint outputs/spe_text_only_old/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --batch_size 32 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --output outputs/spe_text_only_old/test_predictions.json
```

#### 图像单模态推理
```bash
python scripts/infer_image_classifier.py \
    --checkpoint outputs/spe_image_only/best_model.pt \
    --text_features outputs/features_spe_test/features.npy \
    --labels_json outputs/features_spe_test/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --device cuda \
    --hidden_dim 512 \
    --dropout 0.1 \
    --image_size 64 \
    --output outputs/spe_image_only/test_predictions.json
```

### 9.5 单模态训练参数说明

单模态训练参数基于多模态最佳参数调整：
- **TLS数据集**：batch_size=64, learning_rate=1e-4, weight_decay=5e-4
- **SPE数据集**：batch_size=32, learning_rate=3e-4, weight_decay=1e-4
- 其他参数（hidden_dim=512, dropout=0.1, epochs=80）保持一致
- 推理时需确保 `--hidden_dim` 和 `--dropout` 与训练时一致