# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
特征提取脚本 - 从微调后的大模型中提取 softmax 之前的线性层特征

重要说明：
    此脚本用于在微调后的模型上提取特征。使用前需要先对模型进行微调。
    特征提取方式：仅对提示（system/user）token 的隐藏状态做全局平均池化，避免泄露助手回复。

完整流程：
    1. 先使用 LLaMA-Factory 训练脚本对模型进行微调：
       llamafactory-cli train examples/train_lora/llama3_lora_sft.yaml
    
    2. 然后使用此脚本在微调后的模型上提取特征：
       python scripts/extract_features.py \
           --model_name_or_path <base_model_path> \
           --adapter_name_or_path <fine_tuned_adapter_path> \
           --dataset train_without_images \
           --dataset_dir data \
           --output_dir outputs/features \
           --cutoff_len 2048 \
           --per_device_eval_batch_size 4

用法:
    # 使用微调后的 LoRA adapter
    python scripts/extract_features.py \
        --model_name_or_path <base_model_path> \
        --adapter_name_or_path <fine_tuned_adapter_path> \
        --dataset train_without_images \
        --dataset_dir data \
        --output_dir outputs/features
    
    # 使用完整微调后的模型（full fine-tuning）
    python scripts/extract_features.py \
        --model_name_or_path <fine_tuned_model_path> \
        --dataset train_without_images \
        --dataset_dir data \
        --output_dir outputs/features
"""

import json
import os
import sys
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np
import torch
from tqdm import tqdm
from transformers import Trainer

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llamafactory.data import (
    MultiModalDataCollatorForSeq2Seq,
    get_template_and_fix_tokenizer,
)
from llamafactory.extras import logging
from llamafactory.extras.constants import IGNORE_INDEX
from llamafactory.hparams import DataArguments, FinetuningArguments, ModelArguments, TrainingArguments, get_infer_args
from llamafactory.model import load_model, load_tokenizer


class FeatureExtractionDataCollator(MultiModalDataCollatorForSeq2Seq):
    """自定义 Data Collator，移除自定义字段以避免张量转换错误"""
    
    def __call__(self, features: list[dict[str, Any]]) -> dict[str, "torch.Tensor"]:
        # 保存自定义字段（在移除之前）
        # 使用列表而不是字典，保持顺序
        custom_fields_list = []
        for i, feature in enumerate(features):
            role_label = feature.pop("__role_label__", None)
            index = feature.pop("__index__", i)
            custom_fields_list.append({
                "__role_label__": role_label,
                "__index__": index,
            })
        
        # 调用父类方法处理填充
        batch = super().__call__(features)
        
        # 将自定义字段存储到 batch 中（作为元数据，不转换为张量）
        batch["__custom_fields__"] = custom_fields_list
        
        return batch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizer

    from llamafactory.data import Template


logger = logging.get_logger(__name__)


class FeatureExtractionTrainer(Trainer):
    """自定义 Trainer 用于提取特征而不是训练"""

    def __init__(self, content_labels: list[str], output_dir: str, **kwargs):
        super().__init__(**kwargs)
        self.content_labels = content_labels  # 保存 assistant 的 content 作为标签
        self.output_dir = output_dir
        self.all_features = []
        self.all_labels = []
        self.all_indices = []

    @torch.no_grad()
    def prediction_step(
        self,
        model: "PreTrainedModel",
        inputs: Union[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]],
        prediction_loss_only: bool,
        ignore_keys: Optional[list[str]] = None,
    ) -> tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """提取特征：使用全局平均池化获取最后一层 transformer 的隐藏状态（hidden states）"""
        # 处理 inputs 可能是列表的情况（某些情况下 Trainer 会传递列表）
        if isinstance(inputs, list):
            # 如果 inputs 是列表，取第一个元素（通常只有一个）
            inputs = inputs[0] if len(inputs) > 0 else {}
        
        labels_tensor = None
        # BatchEncoding 是 dict 的子类，但为了安全，我们将其转换为普通字典
        # 或者检查是否有 items() 方法（dict-like 对象）
        if hasattr(inputs, "items") and hasattr(inputs, "keys"):
            # 这是一个类似字典的对象（dict 或 BatchEncoding）
            # 从自定义字段中获取索引和标签信息
            custom_fields = inputs.pop("__custom_fields__", None) if "__custom_fields__" in inputs else None
            batch_indices = None
            batch_labels = None
            
            if custom_fields is not None:
                # custom_fields 是一个列表，按批次顺序存储
                batch_indices = []
                batch_labels = []
                for field in custom_fields:
                    batch_indices.append(field["__index__"])
                    # 保存的是 assistant 的 content，不是 role
                    batch_labels.append(field["__role_label__"] if field["__role_label__"] is not None else "")
            
            # 将 inputs 转换为普通字典（处理 BatchEncoding 等情况）
            inputs_dict = dict(inputs) if not isinstance(inputs, dict) else inputs
            labels_tensor = inputs_dict.get("labels")
            # 移除 labels，避免 transformers Trainer 计算损失
            inputs = {k: v for k, v in inputs_dict.items() if k != "labels"}
        else:
            raise ValueError(f"Expected inputs to be dict-like (dict or BatchEncoding), got {type(inputs)}")
        
        # 前向传播获取隐藏状态（hidden states）
        # output_hidden_states=True 会返回所有层的隐藏状态
        outputs = model(**inputs, return_dict=True, output_hidden_states=True)
        
        # 获取最后一层的隐藏状态（在 lm_head 之前）
        # hidden_states 是一个元组，包含所有层的隐藏状态
        # hidden_states[-1] 是最后一层 transformer 的输出
        hidden_states = outputs.hidden_states[-1]  # shape: (batch_size, seq_len, hidden_size)
        
        # 获取模型的隐藏维度
        hidden_size = hidden_states.size(-1)
        
        # 使用提示（prompt）token 的全局平均池化提取特征：
        # 只聚合 system/user 等提示部分的隐藏状态，避免泄露助手回复（标签）信息
        attention_mask = inputs.get("attention_mask", None)

        if attention_mask is not None:
            valid_mask = attention_mask.to(hidden_states.dtype)
        else:
            valid_mask = torch.ones(hidden_states.size()[:2], dtype=hidden_states.dtype, device=hidden_states.device)

        if labels_tensor is not None:
            # labels_tensor 中，提示 token 的标签为 IGNORE_INDEX，助手回复部分为实际 token id
            prompt_mask = (labels_tensor == IGNORE_INDEX).to(hidden_states.dtype)
            pooling_mask = valid_mask * prompt_mask
            # 如果某些序列不存在提示 token，回退到使用全部有效 token，避免出现空集合
            mask_sums = pooling_mask.sum(dim=1)
            fallback_rows = mask_sums == 0
            if fallback_rows.any():
                pooling_mask[fallback_rows] = valid_mask[fallback_rows]
        else:
            pooling_mask = valid_mask

        # 将 pooling_mask 扩展到隐藏维度，并计算平均特征
        mask_expanded = pooling_mask.unsqueeze(-1)
        sum_hidden = (hidden_states * mask_expanded).sum(dim=1)
        token_counts = pooling_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        global_features = sum_hidden / token_counts
        
        # 转换为 numpy 并保存（确保是 float32 类型）
        features_np = global_features.cpu().float().numpy()
        self.all_features.append(features_np)
        
        # 获取对应的标签（从 role_labels 中）
        if batch_labels is not None:
            # 使用从 custom_fields 中获取的标签
            self.all_labels.extend(batch_labels)
            self.all_indices.extend(batch_indices if batch_indices is not None else list(range(len(batch_labels))))
        elif batch_indices is not None:
            # 如果没有从 custom_fields 获取，使用索引从 content_labels 中获取
            indices_np = batch_indices.cpu().numpy() if isinstance(batch_indices, torch.Tensor) else batch_indices
            batch_labels = [self.content_labels[int(idx)] if int(idx) < len(self.content_labels) else "" for idx in indices_np]
            self.all_labels.extend(batch_labels)
            self.all_indices.extend(indices_np.tolist() if isinstance(indices_np, np.ndarray) else indices_np)
        
        # 返回 None 因为我们不需要损失或预测
        return None, None, None

    def save_features(self):
        """保存提取的特征和标签"""
        if not self.is_world_process_zero():
            return
        
        # 合并所有批次的特征
        if len(self.all_features) == 0:
            logger.warning("No features extracted!")
            return
        
        all_features_array = np.concatenate(self.all_features, axis=0)
        
        # 创建输出目录
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 保存特征为 numpy 格式
        features_path = os.path.join(self.output_dir, "features.npy")
        np.save(features_path, all_features_array)
        logger.info(f"Saved features to {features_path}")
        logger.info(f"Features shape: {all_features_array.shape}")
        
        # 保存标签信息
        if len(self.all_labels) > 0:
            labels_path = os.path.join(self.output_dir, "labels.json")
            labels_data = {
                "labels": self.all_labels,  # assistant 的 content 内容
                "indices": self.all_indices,  # 样本在原始数据集中的索引（从 0 开始）
                "num_samples": len(self.all_labels),
                "feature_dim": all_features_array.shape[1],
                "description": "labels 字段包含每个样本中 assistant message 的 content 内容，indices 字段是样本在原始数据集中的索引位置",
                "feature_type": "hidden_states",
                "feature_note": "特征提取自模型最后一层 transformer 的隐藏状态（在 lm_head 之前），仅聚合提示（system/user）token 的隐藏状态，避免包含助手回复内容。维度为 hidden_size（通常 512-8192），比 logits 的 vocab_size（通常几万）小得多，更适合分类任务",
            }
            with open(labels_path, "w", encoding="utf-8") as f:
                json.dump(labels_data, f, ensure_ascii=False, indent=2)
            logger.info(f"Saved labels to {labels_path}")
            
            # 统计标签长度分布（因为现在是 content，不是 role）
            label_lengths = [len(label) for label in self.all_labels]
            logger.info(f"Label statistics:")
            logger.info(f"  - Total samples: {len(self.all_labels)}")
            logger.info(f"  - Average label length: {np.mean(label_lengths):.2f} characters")
            logger.info(f"  - Min label length: {min(label_lengths)} characters")
            logger.info(f"  - Max label length: {max(label_lengths)} characters")
            logger.info(f"  - Sample labels (first 3): {self.all_labels[:3]}")
        
        # 保存特征和标签的映射（可选，用于调试）
        mapping_path = os.path.join(self.output_dir, "feature_label_mapping.jsonl")
        with open(mapping_path, "w", encoding="utf-8") as f:
            for idx, (feature, label) in enumerate(zip(all_features_array, self.all_labels)):
                # 只保存特征的统计信息，不保存完整特征（太大）
                f.write(json.dumps({
                    "index": idx,
                    "label": label,
                    "feature_shape": list(feature.shape),
                    "feature_mean": float(np.mean(feature)),
                    "feature_std": float(np.std(feature)),
                    "feature_min": float(np.min(feature)),
                    "feature_max": float(np.max(feature)),
                }, ensure_ascii=False) + "\n")
        logger.info(f"Saved feature-label mapping to {mapping_path}")




def main():
    """主函数"""
    # 手动解析 output_dir 和 per_device_eval_batch_size（这些参数不在 get_infer_args 中）
    output_dir = "outputs/features"
    per_device_eval_batch_size = 4
    
    # 从命令行参数中提取这些值
    if "--output_dir" in sys.argv:
        idx = sys.argv.index("--output_dir")
        if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("--"):
            output_dir = sys.argv[idx + 1]
            # 从 sys.argv 中移除这些参数，避免被 get_infer_args 报错
            sys.argv.pop(idx)
            sys.argv.pop(idx)
    
    if "--per_device_eval_batch_size" in sys.argv:
        idx = sys.argv.index("--per_device_eval_batch_size")
        if idx + 1 < len(sys.argv) and not sys.argv[idx + 1].startswith("--"):
            per_device_eval_batch_size = int(sys.argv[idx + 1])
            # 从 sys.argv 中移除这些参数，避免被 get_infer_args 报错
            sys.argv.pop(idx)
            sys.argv.pop(idx)
    
    # 解析参数（现在 sys.argv 中已经移除了 output_dir 和 per_device_eval_batch_size）
    model_args, data_args, finetuning_args, _ = get_infer_args()
    
    # 准备数据集（需要 tokenize）
    from llamafactory.data import get_dataset
    
    # 创建训练参数（仅用于数据预处理）
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=per_device_eval_batch_size,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
    )
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # 加载 tokenizer 和模板
    tokenizer_module = load_tokenizer(model_args)
    tokenizer = tokenizer_module["tokenizer"]
    processor = tokenizer_module.get("processor")  # 可能是 None（纯文本模型）
    template = get_template_and_fix_tokenizer(tokenizer, data_args)
    
    # 检查是否提供了微调后的模型或 adapter
    if model_args.adapter_name_or_path is None:
        logger.info(
            "未指定 adapter_name_or_path。\n"
            "如果使用 LoRA 等参数高效微调方法，请使用 --adapter_name_or_path 指定微调后的 adapter 路径。\n"
            "如果使用全参数微调，请确保 --model_name_or_path 指向微调后的模型目录。\n"
            "示例（LoRA）：\n"
            "  python scripts/extract_features.py \\\n"
            "    --model_name_or_path <base_model> \\\n"
            "    --adapter_name_or_path <fine_tuned_adapter> \\\n"
            "    --dataset train_without_images \\\n"
            "    --dataset_dir data \\\n"
            "    --output_dir outputs/features"
        )
    else:
        logger.info(f"将加载微调后的 adapter: {model_args.adapter_name_or_path}")
    
    # 加载模型（不训练模式，但会加载微调后的权重）
    logger.info("正在加载模型（如果提供了 adapter_name_or_path，将加载微调后的权重）...")
    model = load_model(tokenizer, model_args, finetuning_args, is_trainable=False)
    model.eval()
    logger.info("模型加载成功。将使用微调后的权重进行特征提取。")
    
    # 加载原始数据集以提取标签
    # 处理 dataset 参数（可能是字符串或列表）
    if data_args.dataset is None:
        raise ValueError("Dataset name is required. Please specify --dataset")
    
    # 如果 dataset 是列表，取第一个元素；如果是字符串，直接使用
    if isinstance(data_args.dataset, list):
        dataset_name = data_args.dataset[0] if len(data_args.dataset) > 0 else None
        if dataset_name is None:
            raise ValueError("Dataset list is empty")
    else:
        # 如果是逗号分隔的字符串，取第一个
        dataset_name = data_args.dataset.split(",")[0].strip()
    
    logger.info(f"Loading dataset: {dataset_name}")
    
    # 尝试从 dataset_info.json 获取实际文件名
    dataset_info_path = os.path.join(data_args.dataset_dir, "dataset_info.json")
    dataset_file = None
    
    if os.path.exists(dataset_info_path):
        try:
            with open(dataset_info_path, "r", encoding="utf-8") as f:
                dataset_info = json.load(f)
            
            if dataset_name in dataset_info:
                dataset_attr = dataset_info[dataset_name]
                # 优先使用 file_name
                if "file_name" in dataset_attr:
                    dataset_file = os.path.join(data_args.dataset_dir, dataset_attr["file_name"])
                else:
                    # 如果没有 file_name，使用 dataset_name + .json
                    dataset_file = os.path.join(data_args.dataset_dir, f"{dataset_name}.json")
            else:
                # 如果 dataset_info 中没有，使用 dataset_name + .json
                dataset_file = os.path.join(data_args.dataset_dir, f"{dataset_name}.json")
        except Exception as e:
            logger.warning(f"Failed to read dataset_info.json: {e}. Using default filename.")
            dataset_file = os.path.join(data_args.dataset_dir, f"{dataset_name}.json")
    else:
        # 如果没有 dataset_info.json，直接使用 dataset_name + .json
        dataset_file = os.path.join(data_args.dataset_dir, f"{dataset_name}.json")
    
    # 检查文件是否存在
    if not os.path.exists(dataset_file):
        raise FileNotFoundError(
            f"Dataset file not found: {dataset_file}\n"
            f"Please check:\n"
            f"  1. Dataset name: {dataset_name}\n"
            f"  2. Dataset directory: {data_args.dataset_dir}\n"
            f"  3. File exists: {os.path.exists(dataset_file)}"
        )
    
    # 直接读取 JSON 文件来提取标签（避免使用 load_dataset 可能的问题）
    logger.info(f"Reading dataset file: {dataset_file}")
    with open(dataset_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    # 确保是列表格式
    if not isinstance(raw_data, list):
        raise ValueError(f"Dataset file should contain a JSON array, but got {type(raw_data)}")
    
    logger.info(f"Loaded {len(raw_data)} examples from dataset file")
    
    # 提取 assistant 的 content 作为标签（第二个 message 的 content）
    role_labels = []
    logger.info("Extracting assistant content labels from dataset...")
    for example in tqdm(raw_data, desc="Processing dataset"):
        messages = example.get("messages", [])
        # 获取最后一个 message（assistant）的 content 作为标签
        if len(messages) >= 2:
            # 通常最后一个 message 是 assistant 的回复
            assistant_content = messages[-1].get("content", "")
            role_labels.append(assistant_content)
        elif len(messages) == 1:
            # 如果只有一个 message，使用它的 content
            role_labels.append(messages[0].get("content", ""))
        else:
            role_labels.append("")
    
    logger.info(f"Extracted {len(role_labels)} assistant content labels")
    logger.info(f"Sample labels (first 3): {role_labels[:3]}")
    
    # 获取预处理后的数据集
    dataset_module = get_dataset(
        template=template,
        model_args=model_args,
        data_args=data_args,
        training_args=training_args,
        stage="sft",
        tokenizer=tokenizer,
    )
    
    # DatasetModule 是一个 TypedDict，需要使用字典访问方式
    eval_dataset = dataset_module.get("eval_dataset")
    if eval_dataset is None:
        eval_dataset = dataset_module.get("train_dataset")
    
    if eval_dataset is None:
        raise ValueError("No dataset found in dataset_module. Both train_dataset and eval_dataset are None.")
    
    # 将 content_labels（assistant 的 content）添加到数据集中
    def add_labels(example, idx):
        if idx < len(role_labels):
            # 保存 assistant 的 content 作为标签（虽然字段名还是 __role_label__，但实际内容是 content）
            example["__role_label__"] = role_labels[idx]
            example["__index__"] = idx  # 样本在原始数据集中的索引
        return example
    
    eval_dataset = eval_dataset.map(add_labels, with_indices=True)
    
    # 创建自定义 data collator 用于处理填充（移除自定义字段）
    data_collator = FeatureExtractionDataCollator(
        template=template,
        tokenizer=tokenizer,
        processor=processor,  # 可能是 None（纯文本模型）
        label_pad_token_id=IGNORE_INDEX,
        pad_to_multiple_of=8,  # 可选：填充到8的倍数以提高效率
    )
    
    # 创建特征提取 Trainer
    trainer = FeatureExtractionTrainer(
        model=model,
        args=training_args,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        content_labels=role_labels,  # 实际上是 assistant 的 content
        output_dir=output_dir,
    )
    
    # 提取特征
    logger.info("Starting feature extraction...")
    trainer.evaluate()
    
    # 保存特征
    trainer.save_features()
    
    logger.info(f"Feature extraction completed! Features saved to {output_dir}")
    logger.info(f"  - Features: {os.path.join(output_dir, 'features.npy')}")
    logger.info(f"  - Labels: {os.path.join(output_dir, 'labels.json')}")
    logger.info(f"  - Mapping: {os.path.join(output_dir, 'feature_label_mapping.jsonl')}")


if __name__ == "__main__":
    main()

