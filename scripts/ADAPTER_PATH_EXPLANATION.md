# Adapter 路径说明

## 什么是 Adapter 路径？

`adapter_name_or_path` 参数指向的是**包含 adapter 文件的目录**，而不是单个文件。

## LoRA 训练后的文件结构

当使用 LoRA 等参数高效微调方法训练完成后，在 `output_dir` 目录下会生成以下文件：

```
outputs/sft_model/
├── adapter_config.json          # Adapter 配置文件（必需）
├── adapter_model.safetensors     # Adapter 权重文件（或 adapter_model.bin）
├── training_args.bin            # 训练参数
├── trainer_state.json           # 训练状态
└── ...                          # 其他训练相关文件
```

## 关键文件说明

### 1. `adapter_config.json`
- **作用**: 定义 adapter 的配置信息
- **内容**: 包括 LoRA rank、alpha、target modules 等参数
- **必需**: ✅ 是

### 2. `adapter_model.safetensors` 或 `adapter_model.bin`
- **作用**: 存储 adapter 的权重参数
- **格式**: 优先使用 `.safetensors`（更安全），如果没有则使用 `.bin`
- **必需**: ✅ 是

## 如何使用

### 情况 1: 使用最终保存的 Adapter

训练完成后，adapter 会保存在 `output_dir` 指定的目录中：

```bash
# 训练配置
output_dir: outputs/sft_model

# 特征提取时使用
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features
```

### 情况 2: 使用训练过程中的 Checkpoint

训练过程中，每隔 `save_steps` 步会保存一个 checkpoint：

```
outputs/sft_model/
├── checkpoint-500/              # 第 500 步的 checkpoint
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
├── checkpoint-1000/             # 第 1000 步的 checkpoint
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── ...
└── adapter_config.json          # 最终保存的 adapter（训练结束）
    └── adapter_model.safetensors
```

可以使用任意 checkpoint 目录：

```bash
# 使用第 1000 步的 checkpoint
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model/checkpoint-1000 \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features
```

## 验证 Adapter 路径是否正确

检查目录中是否包含必需文件：

```bash
# 检查 adapter 目录
ls outputs/sft_model/

# 应该看到：
# adapter_config.json
# adapter_model.safetensors (或 adapter_model.bin)
```

如果缺少这些文件，说明：
1. 训练可能未完成
2. 路径可能不正确
3. 可能使用了全参数微调（不需要 adapter）

## 全参数微调 vs LoRA

### LoRA（参数高效微调）
- 只保存 adapter 文件（很小，几 MB 到几十 MB）
- 需要 `--adapter_name_or_path` 指定 adapter 目录
- 需要 `--model_name_or_path` 指定基础模型

```bash
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    ...
```

### 全参数微调（Full Fine-tuning）
- 保存完整模型（很大，几 GB 到几十 GB）
- 只需要 `--model_name_or_path` 指定模型目录
- **不需要** `--adapter_name_or_path`

```bash
python scripts/extract_features.py \
    --model_name_or_path outputs/full_sft_model \
    ...
```

## 常见问题

### Q: 路径是文件还是目录？
**A**: 是**目录**，不是文件。指向包含 `adapter_config.json` 和 `adapter_model.safetensors` 的目录。

### Q: 可以使用相对路径吗？
**A**: 可以。相对于当前工作目录。

### Q: 可以使用绝对路径吗？
**A**: 可以。例如：`/path/to/outputs/sft_model`

### Q: 如何知道训练是否完成？
**A**: 检查 `output_dir` 目录下是否有 `adapter_config.json` 和 `adapter_model.safetensors` 文件。

### Q: 可以使用 HuggingFace Hub 上的 adapter 吗？
**A**: 可以。直接使用 HuggingFace Hub 上的模型 ID：
```bash
--adapter_name_or_path username/model-name
```

## 示例

### 示例 1: 本地训练后的 adapter
```bash
# 训练
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml
# output_dir: outputs/sft_model

# 提取特征
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features
```

### 示例 2: 使用特定 checkpoint
```bash
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model/checkpoint-2000 \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features
```

### 示例 3: 使用 HuggingFace Hub 上的 adapter
```bash
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path username/my-lora-adapter \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features
```









