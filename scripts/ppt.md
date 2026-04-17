# ACLE-MFN 多模态网络流量分类系统架构文档

## 目录
1. [系统概述](#系统概述)
2. [整体架构](#整体架构)
3. [数据预处理流程](#数据预处理流程)
4. [文本特征提取](#文本特征提取)
5. [图像特征提取](#图像特征提取)
6. [多模态融合模型](#多模态融合模型)
7. [训练流程](#训练流程)
8. [推理流程](#推理流程)
9. [关键技术点](#关键技术点)

---

## 系统概述

**ACLE-MFN (Adaptive Contrastive Learning Enhanced Multimodal Fusion Network)** 是一个基于文本和图像多模态融合的网络流量分类系统。该系统结合了大语言模型的语义理解能力和流量图像的字节级模式识别能力，实现高精度的网络流量分类。

### 核心特点
- **多模态输入**：文本特征（LLM提取）+ 图像特征（MFR流量图）
- **自适应融合**：门控网络动态调整文本和图像的权重
- **对比学习**：增强模态间语义对齐
- **跨模态注意力**：捕获文本和图像之间的交互关系

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        输入数据                                  │
│  ┌──────────────┐                    ┌──────────────┐          │
│  │ 网络流量文本  │                    │  PCAP文件     │          │
│  │  (JSON格式)  │                    │              │          │
│  └──────┬───────┘                    └──────┬───────┘          │
│         │                                    │                  │
└─────────┼────────────────────────────────────┼──────────────────┘
          │                                    │
          ▼                                    ▼
┌─────────────────────┐            ┌─────────────────────┐
│  文本特征提取模块    │            │  图像特征提取模块    │
│                     │            │                     │
│  1. LLM微调         │            │  1. MFR图像生成     │
│  2. Hidden States   │            │  2. CNN特征提取     │
│  3. 全局平均池化    │            │  3. 特征投影        │
│                     │            │                     │
│  输出: (B, D_t)     │            │  输出: (B, D_i)     │
└──────────┬──────────┘            └──────────┬──────────┘
           │                                   │
           └──────────────┬────────────────────┘
                          ▼
           ┌──────────────────────────────┐
           │   多模态融合网络 (ACLE-MFN)   │
           │                              │
           │  ┌────────────────────────┐  │
           │  │  文本特征投影          │  │
           │  │  Linear + MLP + Norm   │  │
           │  └───────────┬────────────┘  │
           │              │                │
           │  ┌───────────▼────────────┐  │
           │  │  跨模态注意力层        │  │
           │  │  (多层双向Cross-Attn)  │  │
           │  └───────────┬────────────┘  │
           │              │                │
           │  ┌───────────▼────────────┐  │
           │  │  自适应融合层          │  │
           │  │  - 门控网络 (α, β)     │  │
           │  │  - Concat-MLP          │  │
           │  └───────────┬────────────┘  │
           │              │                │
           │  ┌───────────▼────────────┐  │
           │  │  分类头                │  │
           │  │  MLP → num_classes     │  │
           │  └───────────┬────────────┘  │
           └──────────────┼───────────────┘
                          ▼
                   ┌──────────────┐
                   │  分类结果     │
                   │  (类别概率)   │
                   └──────────────┘
```

---

## 数据预处理流程

### 1. MFR图像生成 (mfr_generator.py)

**目的**：将PCAP网络流量文件转换为40×40灰度图像

**流程**：
```
PCAP文件 → 解析数据包 → 提取字节 → 转换为图像
```

**详细步骤**：

1. **数据包解析**
   - 使用 `scapy` 读取PCAP文件
   - 提取每个数据包的IP头部和Payload
   - 每个数据包：IP头部(80字节) + Payload(240字节)

2. **字节序列化**
   - 将字节转换为十六进制字符串
   - IP头部：160个十六进制字符（80字节 × 2）
   - Payload：480个十六进制字符（240字节 × 2）
   - 每个PCAP文件最多提取5个数据包

3. **图像生成**
   - 将3200个十六进制字符（5包 × 640字符）转换为1600字节
   - Reshape为40×40的灰度图像
   - 每个像素值范围：0-255（原始字节值）

**关键特性**：
- **结构化布局**：IP头部在前，Payload在后，保持空间结构
- **固定尺寸**：40×40像素，无需resize
- **无数据增强**：不进行水平翻转（会破坏网络协议结构）

**输出**：
- 训练集：`output_path/train/{class_name}/*.png`
- 测试集：`output_path/test/{class_name}/*.png`

---

## 文本特征提取

### 1. LLM微调阶段

**目的**：在流量分类任务上微调大语言模型，使其理解网络流量语义

**方法**：
- 使用LLaMA-Factory框架进行LoRA微调
- 输入：网络流量的文本描述（JSON格式）
- 输出：微调后的模型权重

**配置示例**：
```yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
finetuning_type: lora
dataset: train_without_images
cutoff_len: 2048
```

### 2. 特征提取阶段 (extract_features.py)

**目的**：从微调后的LLM中提取隐藏状态特征

**关键设计**：

1. **特征来源**
   - 提取最后一层Transformer的隐藏状态（`hidden_states[-1]`）
   - 位置：在`lm_head`之前，维度为`hidden_size`（通常512-8192）
   - 相比logits：维度更小，更适合分类任务

2. **池化策略**（核心创新）
   - **仅聚合提示token**：只对system/user等提示部分的隐藏状态进行全局平均池化
   - **排除助手回复**：显式排除assistant回复部分，避免标签泄露
   - **实现方式**：
     ```python
     # 使用labels中的IGNORE_INDEX标识提示token
     prompt_mask = (labels == IGNORE_INDEX)
     pooling_mask = attention_mask * prompt_mask
     global_features = (hidden_states * pooling_mask).sum(dim=1) / pooling_mask.sum(dim=1)
     ```

3. **输出格式**
   - `features.npy`: (num_samples, hidden_size) 的NumPy数组
   - `labels.json`: 包含标签和索引信息的JSON文件

**优势**：
- ✅ 无标签泄露：只使用输入部分，不使用输出部分
- ✅ 语义丰富：利用LLM的深层语义理解
- ✅ 维度适中：比vocab_size小得多，计算高效

---

## 图像特征提取

### 1. 图像编码器架构 (EnhancedLightCNN)

**输入**：40×40灰度图像 (B, 1, 40, 40)

**架构设计**：

```
输入 (1, 40, 40)
    ↓
Stem: Conv(1→64, 3×3) + BN + GELU
    ↓
Stage1: ConvBlock(64→128, downsample) → 20×20
    ↓
Stage2: ConvBlock(128→192, downsample) → 10×10
    ↓
Stage3: ConvBlock(192→256, downsample) → 5×5
    ↓
Stage4: ConvBlock(256→256) → 5×5
    ↓
AdaptiveAvgPool2d(1) → (B, 256)
    ↓
Linear(256 → hidden_dim) → (B, hidden_dim)
```

**ConvBlock结构**：
- 两个3×3卷积层
- BatchNorm + GELU激活
- SE注意力机制（通道注意力）
- 残差连接

**特点**：
- 轻量级设计，适合40×40小图像
- 使用SE注意力增强特征表达
- 保持原始尺寸，不进行resize

---

## 多模态融合模型

### 1. 模型架构 (AdaptiveContrastiveFusionModel)

#### 1.1 文本特征处理

```python
text_feature (B, D_t)  # 从LLM提取的原始特征
    ↓
Linear(D_t → hidden_dim)  # 投影到统一维度
    ↓
MLP: GELU → Dropout → Linear → GELU → Dropout
    ↓
Residual Connection
    ↓
LayerNorm
    ↓
text_emb (B, hidden_dim)
```

#### 1.2 图像特征处理

```python
image (B, 1, 40, 40)
    ↓
EnhancedLightCNN
    ↓
LayerNorm
    ↓
image_emb (B, hidden_dim)
```

#### 1.3 跨模态注意力层

**双向交叉注意力**：

```
文本增强路径：
text_emb → CrossAttention(text_query, image_kv) → text_enhanced

图像增强路径：
image_emb → CrossAttention(image_query, text_kv) → image_enhanced
```

**CrossAttentionBlock结构**：
- Multi-head Attention (num_heads=4)
- Pre-norm架构
- FFN (hidden_dim → 4×hidden_dim → hidden_dim)
- 残差连接

**多层堆叠**：
- 支持多层交叉注意力（`num_fusion_layers`）
- 每层都进行双向交互
- 逐步增强模态间理解

#### 1.4 自适应融合层

**双重融合策略**：

1. **门控融合**：
   ```python
   gating_input = concat([text_enhanced, image_enhanced])  # (B, 2×hidden_dim)
   gating_logits = GatingNetwork(gating_input)  # (B, 2)
   α, β = softmax(gating_logits)  # 自适应权重
   fused_gating = α × text_enhanced + β × image_enhanced
   ```

2. **拼接融合**：
   ```python
   fused_concat = MLP(concat([text_enhanced, image_enhanced]))
   ```

3. **最终融合**：
   ```python
   fused = 0.6 × fused_gating + 0.4 × fused_concat
   ```

**优势**：
- 样本级自适应：每个样本的α和β不同
- 双重保障：门控+拼接，更鲁棒
- 动态权重：根据样本特征自动调整模态重要性

#### 1.5 分类头

```python
fused (B, hidden_dim)
    ↓
LayerNorm → Dropout
    ↓
Linear(hidden_dim → hidden_dim) → GELU → Dropout
    ↓
Linear(hidden_dim → hidden_dim//2) → GELU → Dropout
    ↓
Linear(hidden_dim//2 → num_classes)
    ↓
logits (B, num_classes)
```

### 2. 损失函数

#### 2.1 分类损失
```python
L_cls = CrossEntropy(logits, labels)
```
- 支持类别权重（处理类别不平衡）
- 支持标签平滑（label_smoothing）

#### 2.2 对比学习损失
```python
# InfoNCE风格
text_norm = normalize(text_emb)
image_norm = normalize(image_emb)
logits = (text_norm @ image_norm.T) / temperature
L_contrast = (CE(logits, labels) + CE(logits.T, labels)) / 2
```

**作用**：
- 拉近同一样本的文本和图像特征
- 推远不同样本的特征
- 增强模态间语义对齐

#### 2.3 对齐损失（可选）
```python
L_align = MSE(text_norm, image_norm)
```

#### 2.4 总损失
```python
L_total = L_cls + λ1 × L_contrast + λ2 × L_align
```

---

## 训练流程

### 1. 数据准备

**步骤1：划分数据集**
- 将原始数据划分为train/val/test（推荐8:1:1）

**步骤2：提取文本特征**
```bash
python scripts/extract_features.py \
    --model_name_or_path <base_model> \
    --adapter_name_or_path <fine_tuned_adapter> \
    --dataset train_without_images \
    --dataset_dir data \
    --output_dir outputs/features \
    --per_device_eval_batch_size 4
```

**步骤3：准备图像数据**
- 确保`train_without_text.json`中包含图像路径
- 图像已通过`mfr_generator.py`生成

### 2. 模型训练

**训练命令**：
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features/features.npy \
    --labels_json outputs/features/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/multimodal \
    --batch_size 32 \
    --epochs 60 \
    --learning_rate 3e-4 \
    --hidden_dim 512 \
    --num_heads 4 \
    --num_fusion_layers 1 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.0 \
    --use_amp
```

**训练过程**：
1. 加载文本特征和图像路径
2. 创建数据加载器（支持数据增强）
3. 初始化模型和优化器
4. 每个epoch：
   - 训练阶段：前向传播 → 计算损失 → 反向传播 → 更新参数
   - 验证阶段：评估验证集性能
   - 保存最佳模型

**训练技巧**：
- 使用混合精度训练（AMP）加速
- 梯度裁剪防止梯度爆炸
- 学习率调度（CosineAnnealing）
- 早停机制（基于验证集准确率）

---

## 推理流程

### 1. 单样本推理

**步骤1：提取文本特征**
```bash
python scripts/extract_features.py \
    --model_name_or_path <base_model> \
    --adapter_name_or_path <fine_tuned_adapter> \
    --dataset test_without_images \
    --dataset_dir data \
    --output_dir outputs/test_features
```

**步骤2：加载模型和推理**
```bash
python scripts/infer_multimodal_classifier.py \
    --checkpoint outputs/multimodal/best_model.pt \
    --text_features outputs/test_features/features.npy \
    --labels_json outputs/test_features/labels.json \
    --image_json data/test_without_text.json \
    --batch_size 32 \
    --device cuda \
    --output outputs/predictions.json
```

**推理过程**：
1. 加载训练好的模型权重
2. 加载文本特征和图像
3. 前向传播获取logits
4. Softmax得到类别概率
5. 选择概率最大的类别作为预测结果

### 2. 批量推理

支持批量处理，自动计算：
- 准确率（Accuracy）
- 精确率（Precision）
- 召回率（Recall）
- F1分数
- 每类别的详细指标

---

## 关键技术点

### 1. 无标签泄露的特征提取
- **问题**：如果使用完整序列的隐藏状态，会包含标签信息
- **解决**：只对提示token进行池化，显式排除助手回复
- **实现**：利用`IGNORE_INDEX`标识提示部分

### 2. 自适应模态融合
- **问题**：不同样本中文本和图像的重要性不同
- **解决**：门控网络动态生成权重α和β
- **优势**：样本级自适应，更灵活

### 3. 对比学习增强
- **问题**：文本和图像特征可能不在同一语义空间
- **解决**：对比损失拉近同一样本的不同模态特征
- **效果**：增强模态间语义对齐

### 4. 跨模态注意力
- **问题**：简单的特征拼接无法捕获模态间交互
- **解决**：双向交叉注意力机制
- **效果**：文本和图像特征相互增强

### 5. 结构化图像处理
- **问题**：网络流量图像有明确的结构（IP头部+Payload）
- **解决**：保持40×40原始尺寸，不进行破坏结构的增强
- **优势**：保留协议字段的空间关系

---