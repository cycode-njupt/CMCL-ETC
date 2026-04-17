# LLaMA-Factory-MultiModal

基于 LLaMA-Factory 的多模态网络流量分类实验工程。项目保留了 LLaMA-Factory 的大模型微调能力，并在此基础上增加了面向流量文本特征、灰度流量图像和多模态融合分类的训练、推理、特征提取与消融实验脚本。

核心思路是先用 LLaMA-Factory 对文本化流量序列进行监督微调，再从微调后的大模型中抽取最后一层 hidden states 作为文本表示；图像侧使用轻量 CNN 编码灰度流量图；最终通过 ACLE-MFN（Adaptive Contrastive Learning Enhanced Multimodal Fusion Network）进行跨模态注意力、动态门控融合和对比学习增强分类。

原始 LLaMA-Factory README 已保留为 `README_upstream.md`。

## 功能特性

- 基于 LLaMA-Factory 的 LoRA / QLoRA / 全参微调流程。
- 使用 `scripts/extract_features.py` 从微调后的模型抽取 hidden states 特征，避免把 assistant 回复 token 纳入特征，降低标签泄露风险。
- 支持文本单模态、图像单模态和文本-图像多模态分类。
- 多模态模型包含轻量 CNN、Coordinate Attention、双向跨模态注意力、自适应门控融合、InfoNCE 风格对比学习和可选对齐损失。
- 支持 few-shot 分层采样、类别权重、AMP 混合精度、断点续训、TensorBoard 日志和常用消融开关。
- 内置训练、推理、F1 统计、损失曲线绘制和 t-SNE 可视化辅助脚本。

## 项目结构

```text
.
├── data/                         # 示例数据与当前实验数据
├── examples/                     # LLaMA-Factory 训练、推理和特征提取配置
├── scripts/                      # 特征提取、分类器训练/推理、实验分析脚本
├── src/llamafactory/             # LLaMA-Factory 主体代码
├── src/multimodal/               # 多模态数据集、模型和训练工具
├── tests/                        # 上游测试用例
├── pyproject.toml
├── setup.py
└── requirements.txt
```

重要脚本：

- `scripts/extract_features.py`：从微调后的 LLM adapter 或完整模型中提取文本 hidden states。
- `scripts/train_multimodal_classifier.py`：训练 ACLE-MFN 多模态分类器。
- `scripts/infer_multimodal_classifier.py`：加载多模态分类器 checkpoint 做推理和评估。
- `scripts/train_text_classifier.py` / `scripts/infer_text_classifier.py`：文本单模态基线。
- `scripts/train_image_classifier.py` / `scripts/infer_image_classifier.py`：图像单模态基线。
- `scripts/MULTIMODAL_WORKFLOW.md`：更完整的实验命令与消融实验记录。

## 环境要求

- Python >= 3.9
- PyTorch 与 CUDA 环境（建议使用 GPU）
- Windows / Linux 均可运行，训练大模型时建议使用 Linux 或 WSL
- Git LFS 可选：后续如果要提交超过 100 MB 的权重或特征文件，建议改用 Git LFS

## 安装

```bash
conda create -n llamafactory-mm python=3.10 -y
conda activate llamafactory-mm

pip install -e ".[torch,metrics]"
pip install tensorboard pillow scikit-learn
```

如果只运行 LLaMA-Factory 基础能力，也可以按原项目方式安装：

```bash
pip install -r requirements.txt
pip install -e .
```

## 数据说明

当前仓库中的关键数据文件：

- `data/train_without_images.json`：文本模态训练数据，采用 ShareGPT 风格 `messages` 结构。
- `data/test_without_images.json`：文本模态测试数据。
- `data/train_without_text.json`：图像模态训练数据，`images` 字段指向灰度流量图路径。
- `data/test_without_text.json`：图像模态测试数据。
- `data/multimodal_dataset_new_train.json` / `data/multimodal_dataset_new_test.json`：包含文本和图像字段的多模态数据。

文本特征和图像样本依靠索引对齐。训练或推理前请确保 `labels.json` 中的 `indices` 能正确对应到图像 JSON 中的记录，否则会出现模态错配。

## 快速开始

### 1. 微调文本模型

可以直接使用示例配置：

```bash
llamafactory-cli train examples/train_and_extract_features.yaml
```

常用配置项在 `examples/train_and_extract_features.yaml` 中，包括基础模型、LoRA 参数、数据集名称、训练轮数、batch size 和输出目录。默认示例使用：

```yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset: train_without_images
output_dir: outputs/sft_model_for_features
finetuning_type: lora
```

### 2. 提取训练集文本特征

```bash
python scripts/extract_features.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --adapter_name_or_path outputs/sft_model_for_features \
  --dataset train_without_images \
  --dataset_dir data \
  --output_dir outputs/features_train \
  --cutoff_len 2048 \
  --per_device_eval_batch_size 4 \
  --trust_remote_code True
```

输出文件：

- `outputs/features_train/features.npy`
- `outputs/features_train/labels.json`
- `outputs/features_train/feature_label_mapping.jsonl`

### 3. 提取测试集文本特征

```bash
python scripts/extract_features.py \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --adapter_name_or_path outputs/sft_model_for_features \
  --dataset test_without_images \
  --dataset_dir data \
  --output_dir outputs/features_test \
  --cutoff_len 2048 \
  --per_device_eval_batch_size 4 \
  --trust_remote_code True
```

### 4. 训练多模态分类器

```bash
python scripts/train_multimodal_classifier.py \
  --text_features outputs/features_train/features.npy \
  --labels_json outputs/features_train/labels.json \
  --image_json data/train_without_text.json \
  --output_dir outputs/multimodal \
  --batch_size 32 \
  --epochs 60 \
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

训练完成后，主要产物会写入 `outputs/multimodal/`：

- `best_model.pt`：验证集效果最好的模型。
- `checkpoint.pt`：最近一次 checkpoint。
- `metrics.json`：训练和评估指标。
- `runs/`：TensorBoard 日志。

### 5. 多模态推理与评估

推理时的模型结构参数必须与训练时一致，例如 `hidden_dim`、`num_heads`、`num_fusion_layers`、`dropout`、`lambda_contrastive` 和 `lambda_align`。

```bash
python scripts/infer_multimodal_classifier.py \
  --checkpoint outputs/multimodal/best_model.pt \
  --text_features outputs/features_test/features.npy \
  --labels_json outputs/features_test/labels.json \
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
  --output outputs/multimodal/test_predictions.json
```

## 单模态基线

文本单模态：

```bash
python scripts/train_text_classifier.py \
  --text_features outputs/features_train/features.npy \
  --labels_json outputs/features_train/labels.json \
  --output_dir outputs/text_only \
  --batch_size 32 \
  --epochs 60 \
  --hidden_dim 512 \
  --dropout 0.1 \
  --learning_rate 3e-4 \
  --use_amp \
  --skip_test_split
```

图像单模态：

```bash
python scripts/train_image_classifier.py \
  --text_features outputs/features_train/features.npy \
  --labels_json outputs/features_train/labels.json \
  --image_json data/train_without_text.json \
  --output_dir outputs/image_only \
  --batch_size 32 \
  --epochs 60 \
  --hidden_dim 512 \
  --dropout 0.1 \
  --learning_rate 3e-4 \
  --use_amp \
  --skip_test_split
```

## Few-shot 和消融实验

few-shot 分层采样：

```bash
python scripts/train_multimodal_classifier.py \
  --text_features outputs/features_train/features.npy \
  --labels_json outputs/features_train/labels.json \
  --image_json data/train_without_text.json \
  --output_dir outputs/multimodal_fewshot \
  --few_shot_ratio 0.1 \
  --batch_size 32 \
  --epochs 60 \
  --hidden_dim 512 \
  --num_heads 8 \
  --num_fusion_layers 2 \
  --use_amp \
  --skip_test_split
```

常用消融开关：

- `--num_fusion_layers 0`：禁用跨模态注意力层。
- `--disable_adaptive_gating`：禁用自适应门控。
- `--use_fixed_weights --fixed_alpha 0.5 --fixed_beta 0.5`：使用固定模态权重。
- `--lambda_contrastive 0.0`：关闭对比学习损失。
- `--lambda_align 0.0`：关闭对齐损失。

更多实验命令见 `scripts/MULTIMODAL_WORKFLOW.md` 和 `scripts/ABLATION_STUDY_DESIGN.md`。

## 注意事项

- `.env.local`、`outputs/`、checkpoint、模型权重和 `.npy` 特征文件已默认加入 `.gitignore`，避免把本地密钥、训练产物和大文件误传到 GitHub。
- 当前仓库内的数据 JSON 文件最大约 49 MB，未超过 GitHub 单文件 100 MB 限制。后续如果生成更大的数据、权重或特征，请使用 Git LFS 或外部存储。
- `scripts/extract_features.py` 会要求提供 `--adapter_name_or_path`，请确保该目录中存在 `adapter_config.json` 和 `adapter_model.safetensors` 或等价权重文件。
- 多模态训练要求文本特征、标签和图像 JSON 严格按索引对齐。
- 本项目基于 Apache-2.0 许可的 LLaMA-Factory，原始项目见 <https://github.com/hiyouga/LLaMA-Factory>。

## License

本项目沿用 Apache License 2.0。详见 `LICENSE`。
