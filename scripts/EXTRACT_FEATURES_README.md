# 特征提取使用说明

## 概述

这个脚本用于从**微调后的大模型**中提取隐藏状态（hidden states）特征，并将特征和对应的标签保存下来，用于后续的分类器训练。

**重要提示**：此脚本需要在微调后的模型上运行，而不是原始预训练模型。请先使用 LLaMA-Factory 对模型进行微调，然后再使用此脚本提取特征。

## 功能特点

1. **提取特征**：从模型最后一层 transformer 的隐藏状态（在 lm_head 之前）提取特征
   - **特征维度**：hidden_size（通常 512, 1024, 2048, 4096, 8192 等）
   - **相比 logits**：维度更小（logits 维度是 vocab_size，通常几万），更适合分类任务
   - **提取方式**：仅对提示（system/user）token 的隐藏状态进行全局平均池化，显式排除助手回复，避免标签泄露
2. **保存标签**：从数据集的 `role` 字段提取标签信息
3. **保存格式**：
   - `features.npy`: NumPy 格式的特征矩阵 (num_samples, vocab_size)
   - `labels.json`: JSON 格式的标签信息
   - `feature_label_mapping.jsonl`: 特征和标签的映射关系（包含统计信息）

## 完整流程

### 步骤 1: 微调模型

首先，使用 LLaMA-Factory 对模型进行微调。创建一个训练配置文件（例如 `examples/train_lora/llama3_lora_sft.yaml`），然后运行：

```bash
llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml
```

或者使用 Python：

```bash
python src/train.py examples/train_lora/llama3_lora_sft.yaml
```

训练配置示例（`examples/train_lora/llama3_lora_sft.yaml`）：

```yaml
### model
model_name_or_path: Qwen/Qwen2.5-0.5B
trust_remote_code: true

### method
finetuning_type: lora

### dataset
dataset: train_without_images
dataset_dir: data
cutoff_len: 2048
overwrite_cache: true
preprocessing_num_workers: 16

### output
output_dir: outputs/sft_model
logging_steps: 10
save_steps: 500
```

### 步骤 2: 提取特征

微调完成后，使用此脚本在微调后的模型上提取特征。

#### 使用 LoRA Adapter（推荐）

如果使用 LoRA 等参数高效微调方法：

```bash
python scripts/extract_features.py \
    --model_name_or_path <base_model_path> \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

#### 使用完整微调后的模型

如果进行了全参数微调（full fine-tuning）：

```bash
python scripts/extract_features.py \
    --model_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

### 参数说明

- `--model_name_or_path`: 基础模型路径（使用 LoRA 时）或完整微调后的模型路径
- `--adapter_name_or_path`: **微调后的 adapter 目录路径**（LoRA 等参数高效微调方法必需）
  - 这是**目录路径**，不是文件路径
  - 该目录应包含 `adapter_config.json` 和 `adapter_model.safetensors`（或 `.bin`）文件
  - 通常是训练配置中的 `output_dir` 值，或其中的某个 checkpoint 目录（如 `outputs/sft_model/checkpoint-1000`）
  - 详细说明请查看 `scripts/ADAPTER_PATH_EXPLANATION.md`
- `--dataset`: 数据集名称（在 `dataset_info.json` 中定义）
- `--dataset_dir`: 数据集目录（默认为 `data`）
- `--output_dir`: 输出目录（默认为 `outputs/features`）
- `--cutoff_len`: 序列最大长度（默认 2048）
- `--per_device_eval_batch_size`: 每个设备的批次大小（默认 4）
- `--template`: 模板名称（可选，默认自动检测）
- `--trust_remote_code`: 是否信任远程代码（某些模型需要）

### 完整示例

```bash
# 示例 1: 使用 LoRA 微调后的模型提取特征
# 假设已经使用 LoRA 在 outputs/sft_model 目录下训练了模型
python scripts/extract_features.py \
    --model_name_or_path Qwen/Qwen2.5-0.5B \
    --adapter_name_or_path outputs/sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4 \
    --trust_remote_code True

# 示例 2: 使用完整微调后的模型提取特征
# 假设进行了全参数微调，模型保存在 outputs/full_sft_model
python scripts/extract_features.py \
    --model_name_or_path outputs/full_sft_model \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --cutoff_len 2048 \
    --per_device_eval_batch_size 4
```

## 输出文件说明

### 1. `features.npy`

NumPy 数组格式的特征文件：
- **形状**: `(num_samples, hidden_size)`
- **数据类型**: `float32`
- **内容**: 每个样本提示部分（system/user token）的全局特征向量，已排除助手回复
- **维度说明**: 
  - `hidden_size` 是模型的隐藏维度，通常为 512, 1024, 2048, 4096, 8192 等
  - 比 logits 的 `vocab_size`（通常几万）小得多，更适合分类任务
  - 可以通过 `model.config.hidden_size` 查看具体值

> **注意**：如果之前使用旧版本脚本生成过 `features.npy` / `labels.json`，请重新运行本脚本，以获得排除助手回复的新特征。

**加载方式**:
```python
import numpy as np
features = np.load("outputs/features/features.npy")
print(f"Features shape: {features.shape}")  # (num_samples, vocab_size)
```

### 2. `labels.json`

JSON 格式的标签信息：
```json
{
  "labels": ["flipboard.com", "cookielaw.org", "..."],
  "indices": [0, 1, 2, ...],
  "num_samples": 395570,
  "feature_dim": 4096
}
```

- `labels`: 每个样本最后一条 assistant message 的 `content`（例如网站域名）
- `indices`: 样本在原始数据集中的索引
- `num_samples`: 样本数量
- `feature_dim`: 特征维度（隐藏状态维度）

**加载方式**:
```python
import json
with open("outputs/features/labels.json", "r", encoding="utf-8") as f:
    labels_data = json.load(f)
    labels = labels_data["labels"]
    indices = labels_data["indices"]
```

### 3. `feature_label_mapping.jsonl`

每行一个 JSON 对象，包含特征统计信息：
```json
{"index": 0, "label": "user", "feature_shape": [32000], "feature_mean": 0.001, "feature_std": 0.5, "feature_min": -10.0, "feature_max": 10.0}
```

用于调试和验证特征提取的正确性。

## 使用提取的特征训练分类器

### 示例代码

```python
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 加载特征和标签
features = np.load("outputs/features/features.npy")
with open("outputs/features/labels.json", "r", encoding="utf-8") as f:
    labels_data = json.load(f)
    labels = labels_data["labels"]

# 将标签转换为数字
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(labels)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    features, y, test_size=0.2, random_state=42, stratify=y
)

# 训练分类器
clf = LogisticRegression(max_iter=1000, random_state=42)
clf.fit(X_train, y_train)

# 评估
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))
```

## 注意事项

1. **必须先微调模型**: 此脚本用于在微调后的模型上提取特征，请先使用 LLaMA-Factory 对模型进行微调
2. **加载微调权重**: 使用 `--adapter_name_or_path` 指定微调后的 adapter 路径（LoRA 等），或使用 `--model_name_or_path` 指定完整微调后的模型路径
3. **内存使用**: 特征文件可能很大（num_samples × vocab_size），确保有足够的磁盘空间和内存
4. **批次大小**: 根据 GPU 内存调整 `per_device_eval_batch_size`
5. **序列长度**: 根据数据特点调整 `cutoff_len`，过长的序列会占用更多内存
6. **标签提取**: 脚本会提取每个样本最后一个 message 的 `role` 字段作为标签

## 故障排除

### 1. 未指定微调后的模型

**错误**: "未指定 adapter_name_or_path！"

**解决**: 
- 如果使用 LoRA 微调，添加 `--adapter_name_or_path <微调后的adapter路径>`
- 如果使用全参数微调，确保 `--model_name_or_path` 指向微调后的模型目录

### 2. 内存不足

- 减小 `per_device_eval_batch_size`
- 减小 `cutoff_len`
- 使用更小的模型

### 3. 数据集格式错误

确保 `data/train_without_images.json` 格式正确：
```json
[
  {
    "messages": [
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ]
  }
]
```

### 4. 模型加载失败

- 检查模型路径和 adapter 路径是否正确
- 确保微调已完成，checkpoint 文件存在
- 尝试添加 `--trust_remote_code True`
- 确保有足够的磁盘空间下载模型

### 5. Adapter 路径错误

**错误**: 找不到 adapter 文件或路径不正确

**解决**: 
- `--adapter_name_or_path` 必须是**目录路径**，不是文件路径
- 确保目录中包含以下文件：
  - `adapter_config.json`（必需）
  - `adapter_model.safetensors` 或 `adapter_model.bin`（必需）
- 检查路径是否正确：
  ```bash
  ls outputs/sft_model/
  # 应该看到 adapter_config.json 和 adapter_model.safetensors
  ```
- 如果是多 adapter 合并，使用逗号分隔：`--adapter_name_or_path adapter1,adapter2`
- 详细说明请查看 `scripts/ADAPTER_PATH_EXPLANATION.md`

## 技术细节

1. **模型加载**: 脚本会自动加载微调后的权重（通过 `adapter_name_or_path` 或微调后的模型路径）
2. **特征提取方式**: 仅对提示（system/user）token 的隐藏状态做平均池化（借助 `labels == IGNORE_INDEX` 过滤助手 token），杜绝标签泄露
3. **特征维度**: 等于模型的隐藏维度（hidden_size），通常为 512-8192，远小于 vocab_size
4. **特征来源**: 从模型最后一层 transformer 的输出提取（在 lm_head 线性层之前）
5. **标签来源**: 从原始数据集的 `messages` 字段中提取最后一个 message（assistant）的 `content`
6. **微调方法支持**: 支持 LoRA、QLoRA、全参数微调等多种微调方法

### 为什么使用隐藏状态而不是 logits？

- **维度优势**: hidden_size（512-8192）<< vocab_size（几万到几十万）
- **计算效率**: 更小的特征维度意味着更快的分类器训练和推理
- **信息密度**: 隐藏状态包含丰富的语义信息，适合下游分类任务
- **内存友好**: 存储和加载特征文件所需内存更少

## 联系与支持

如有问题，请查看项目文档或提交 issue。

