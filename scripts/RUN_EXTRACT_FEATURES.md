# 运行特征提取脚本

## 快速开始

### 1. 使用 LoRA Adapter（推荐）

如果你使用 LoRA 等参数高效微调方法：

```bash
python scripts/extract_features.py \
    --model_name_or_path <基础模型路径> \
    --adapter_name_or_path <微调后的adapter目录> \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

**实际示例**：
```bash
# 假设基础模型是 Qwen2.5-0.5B，微调后的 adapter 在 outputs/sft_model
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4 \
    --trust_remote_code
```

### 2. 使用完整微调后的模型

如果你进行了全参数微调（full fine-tuning）：

```bash
python scripts/extract_features.py \
    --model_name_or_path <微调后的模型路径> \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

**实际示例**：
```bash
# 假设完整微调后的模型在 outputs/sft_model
python scripts/extract_features.py \
    --model_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

## 参数说明

### 必需参数

- `--model_name_or_path`: 
  - **LoRA 模式**：基础模型路径（如 `Qwen/Qwen2.5-0.5B` 或本地路径）
  - **全参数微调模式**：微调后的完整模型路径
- `--dataset`: 数据集名称（在 `data/dataset_info.json` 中定义，如 `train_without_images`）

### 可选参数

- `--adapter_name_or_path`: **LoRA 模式必需**
  - 微调后的 adapter **目录**路径（不是文件路径）
  - 该目录应包含 `adapter_config.json` 和 `adapter_model.safetensors`
  - 示例：`outputs/sft_model` 或 `outputs/sft_model/checkpoint-1000`
- `--dataset_dir`: 数据集目录（默认：`data`）
- `--output_dir`: 特征输出目录（默认：`outputs/features`）
- `--cutoff_len`: 序列最大长度（默认：`2048`）
- `--per_device_eval_batch_size`: 每个设备的批次大小（默认：`4`）
  - 根据 GPU 内存调整，内存越大可以设置越大
- `--template`: 模板名称（可选，默认自动检测）
- `--trust_remote_code`: 是否信任远程代码（某些模型需要，如 Qwen）

## 完整工作流程示例

### 步骤 1: 微调模型

首先使用 LLaMA-Factory 进行微调：

```bash
# 使用 LoRA 微调
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml

# 或使用 Python
python src/train.py examples/train_lora/llama3_lora_sft.yaml
```

训练配置示例（`examples/train_lora/llama3_lora_sft.yaml`）：
```yaml
### model
model_name_or_path: Qwen/Qwen2.5-0.5B
trust_remote_code: true

### method
finetuning_type: lora
lora_rank: 8
lora_alpha: 16

### dataset
dataset: train_without_images
dataset_dir: data
cutoff_len: 2048

### output
output_dir: outputs/sft_model
```

### 步骤 2: 提取特征

微调完成后，提取特征：

```bash
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 8 \
    --trust_remote_code
```

## 输出文件

运行完成后，在 `output_dir` 目录下会生成：

1. **`features.npy`**: NumPy 格式的特征矩阵
   - 形状：`(num_samples, hidden_size)`
   - 数据类型：`float32`
   - 特征来源：仅对提示（system/user）token 的隐藏状态做平均池化，显式排除助手回复，杜绝标签泄露
   - 特征维度：`hidden_size`（通常 512-8192，取决于模型）

2. **`labels.json`**: JSON 格式的标签信息
   - 包含每个样本的 assistant content 和索引

3. **`feature_label_mapping.jsonl`**: 特征和标签的映射关系

## 常见问题

### Q: adapter_name_or_path 应该指向哪里？

A: 指向包含 adapter 文件的**目录**，例如：
- `outputs/sft_model`（最终 adapter）
- `outputs/sft_model/checkpoint-1000`（某个 checkpoint 的 adapter）

该目录应包含：
- `adapter_config.json`
- `adapter_model.safetensors`（或 `adapter_model.bin`）

### Q: 如何查看模型的 hidden_size？

A: 运行脚本后，日志会显示特征维度。也可以通过以下方式查看：
```python
from transformers import AutoConfig
config = AutoConfig.from_pretrained("<model_path>")
print(config.hidden_size)
```

### Q: 批次大小如何设置？

A: 根据 GPU 内存调整：
- 4GB GPU: `--per_device_eval_batch_size 1-2`
- 8GB GPU: `--per_device_eval_batch_size 4-8`
- 16GB+ GPU: `--per_device_eval_batch_size 8-16`

### Q: 特征维度是多少？

A: 提取的是**隐藏状态（hidden states）**，维度为 `hidden_size`：
- 小模型（如 Qwen2.5-0.5B）：通常 512-1024
- 中等模型（如 Qwen2.5-7B）：通常 2048-4096
- 大模型（如 Qwen2.5-72B）：通常 8192

这比 logits 的 `vocab_size`（通常几万）小得多，更适合分类任务。

## 验证运行

运行后，你应该看到类似输出：

```
Loading dataset: train_without_images
Extracted 1000 assistant content labels
正在加载模型...
模型加载成功。将使用微调后的权重进行特征提取。
Starting feature extraction...
Saved features to outputs/features/features.npy
Features shape: (1000, 2048)
Feature dimension: 2048 (hidden_size, much smaller than vocab_size)
Saved labels to outputs/features/labels.json
Feature extraction completed!
```

