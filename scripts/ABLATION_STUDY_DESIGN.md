# 消融实验设计方案

## 一、消融实验的整体思路

消融实验分为两个层次：
1. **单模态基线实验**：测试仅使用文本或仅使用图像的性能（已实现）
2. **多模态组件消融实验**：在多模态框架内逐步移除各个组件，测试每个组件的贡献

**重要说明**：消融实验不是回到单模态，而是在**多模态框架内**测试各组件的必要性。

---

## 二、单模态基线实验（已完成）

### 2.1 文本单模态（Text-Only）
- **模型**：`TextClassifier` - 仅使用LLM提取的文本特征
- **训练脚本**：`scripts/train_text_classifier.py`
- **推理脚本**：`scripts/infer_text_classifier.py`
- **架构**：与ACLE-MFN中的文本分支完全一致（`text_in` + `text_proj` + `text_norm` + `classifier`）

### 2.2 图像单模态（Image-Only）
- **模型**：`ImageClassifier` - 仅使用MFR灰度图像
- **训练脚本**：`scripts/train_image_classifier.py`
- **推理脚本**：`scripts/infer_image_classifier.py`
- **架构**：与ACLE-MFN中的图像分支完全一致（`EnhancedLightCNN` + `norm` + `classifier`）

---

## 三、多模态组件消融实验（核心部分）

所有消融实验都使用**相同的多模态框架**（`AdaptiveContrastiveFusionModel`），通过修改超参数来禁用特定组件。

### 3.1 移除跨模态注意力（w/o Cross-Attention）
- **设置**：`--num_fusion_layers 0`
- **说明**：不使用跨模态注意力，文本和图像特征直接进入融合层
- **训练命令示例**：
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features/features.npy \
    --labels_json outputs/features/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/ablation/wo_crossattn \
    --num_fusion_layers 0 \
    --lambda_contrastive 0.1 \
    --lambda_align 0.05 \
    # ... 其他参数
```

### 3.2 移除对比学习（w/o Contrastive Learning）
- **设置**：`--lambda_contrastive 0.0`
- **说明**：不使用InfoNCE对比损失，仅保留分类损失和对齐损失
- **训练命令示例**：
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features/features.npy \
    --labels_json outputs/features/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/ablation/wo_contrastive \
    --lambda_contrastive 0.0 \
    --lambda_align 0.05 \
    # ... 其他参数
```

### 3.3 移除对齐损失（w/o Alignment Loss）
- **设置**：`--lambda_align 0.0`
- **说明**：不使用MSE对齐损失，仅保留分类损失和对比损失
- **训练命令示例**：
```bash
python scripts/train_multimodal_classifier.py \
    --text_features outputs/features/features.npy \
    --labels_json outputs/features/labels.json \
    --image_json data/train_without_text.json \
    --output_dir outputs/ablation/wo_align \
    --lambda_contrastive 0.1 \
    --lambda_align 0.0 \
    # ... 其他参数
```

### 3.4 移除自适应门控（w/o Adaptive Gating）
- **需要修改模型代码**：在`AdaptiveContrastiveFusionModel`中添加一个配置选项
- **设置**：`use_adaptive_gating=False`（需要添加此参数）
- **说明**：不使用门控网络，仅使用拼接+MLP融合（`fusion_mlp`）
- **实现方式**：修改`forward`方法，当`use_adaptive_gating=False`时，跳过门控网络，直接使用`fused_concat`

### 3.5 固定权重融合（Fixed Weight Fusion）
- **需要修改模型代码**：在`AdaptiveContrastiveFusionModel`中添加固定权重选项
- **设置**：`use_fixed_weights=True, fixed_alpha=0.5, fixed_beta=0.5`
- **说明**：不使用门控网络，固定文本和图像的融合权重为0.5:0.5
- **实现方式**：修改`forward`方法，当`use_fixed_weights=True`时，使用固定权重而非门控网络输出

### 3.6 仅拼接融合（Concat-Only）
- **设置**：移除门控融合，仅使用`fusion_mlp`处理拼接特征
- **说明**：最简单的多模态融合方式，作为最弱基线
- **实现方式**：与3.4类似，但完全移除门控网络

### 3.7 组合消融实验

#### 3.7.1 无跨模态注意力 + 无对比学习
```bash
--num_fusion_layers 0 --lambda_contrastive 0.0
```

#### 3.7.2 无跨模态注意力 + 无对齐损失
```bash
--num_fusion_layers 0 --lambda_align 0.0
```

#### 3.7.3 无对比学习 + 无对齐损失
```bash
--lambda_contrastive 0.0 --lambda_align 0.0
```

#### 3.7.4 仅分类损失（最简多模态）
```bash
--num_fusion_layers 0 --lambda_contrastive 0.0 --lambda_align 0.0
```

---

## 四、消融实验表格设计

建议在论文中使用如下表格展示消融实验结果：

| 方法 | 跨模态注意力 | 对比学习 | 对齐损失 | 自适应门控 | Acc | F1 |
|------|------------|---------|---------|-----------|-----|-----|
| Text-Only | - | - | - | - | X.XX | X.XX |
| Image-Only | - | - | - | - | X.XX | X.XX |
| Concat-Only | ✗ | ✗ | ✗ | ✗ | X.XX | X.XX |
| + Cross-Attention | ✓ | ✗ | ✗ | ✗ | X.XX | X.XX |
| + Contrastive | ✓ | ✓ | ✗ | ✗ | X.XX | X.XX |
| + Alignment | ✓ | ✓ | ✓ | ✗ | X.XX | X.XX |
| + Adaptive Gating | ✓ | ✓ | ✓ | ✓ | X.XX | X.XX |
| **ACLE-MFN (Full)** | **✓** | **✓** | **✓** | **✓** | **X.XX** | **X.XX** |

**说明**：
- ✓ 表示使用该组件
- ✗ 表示不使用该组件
- - 表示不适用（单模态实验）

---

## 五、需要修改的代码

### 5.1 在`FusionConfig`中添加新参数

```python
@dataclass
class FusionConfig:
    # ... 现有参数 ...
    use_adaptive_gating: bool = True  # 是否使用自适应门控
    use_fixed_weights: bool = False   # 是否使用固定权重
    fixed_alpha: float = 0.5          # 固定权重alpha（文本）
    fixed_beta: float = 0.5           # 固定权重beta（图像）
```

### 5.2 修改`AdaptiveContrastiveFusionModel.forward`方法

在融合部分添加条件判断：

```python
# 自适应门控融合
if self.config.use_adaptive_gating:
    gating_input = torch.cat([text_enhanced, image_enhanced], dim=-1)
    gating_logits = self.gating_network(gating_input)
    fusion_weights = F.softmax(gating_logits, dim=-1)
    alpha = fusion_weights[:, 0:1]
    beta = fusion_weights[:, 1:2]
    fused_gating = alpha * text_enhanced + beta * image_enhanced
elif self.config.use_fixed_weights:
    # 固定权重融合
    fused_gating = self.config.fixed_alpha * text_enhanced + self.config.fixed_beta * image_enhanced
else:
    # 仅使用拼接融合（门控部分设为0）
    fused_gating = torch.zeros_like(text_enhanced)  # 或直接设为0

# 拼接+MLP融合
fused_concat = self.fusion_mlp(torch.cat([text_enhanced, image_enhanced], dim=-1))

# 最终融合
if self.config.use_adaptive_gating or self.config.use_fixed_weights:
    fused = 0.6 * fused_gating + 0.4 * fused_concat
else:
    fused = fused_concat  # 仅使用拼接融合
```

### 5.3 在`train_multimodal_classifier.py`中添加命令行参数

```python
parser.add_argument("--use_adaptive_gating", action="store_true", default=True,
                   help="Use adaptive gating network (default: True)")
parser.add_argument("--use_fixed_weights", action="store_true",
                   help="Use fixed weight fusion instead of gating")
parser.add_argument("--fixed_alpha", type=float, default=0.5,
                   help="Fixed weight for text modality (when use_fixed_weights=True)")
parser.add_argument("--fixed_beta", type=float, default=0.5,
                   help="Fixed weight for image modality (when use_fixed_weights=True)")
```

---

## 六、实验执行建议

### 6.1 实验顺序
1. 先运行单模态基线（Text-Only, Image-Only）
2. 运行完整ACLE-MFN作为上界
3. 逐步移除组件，观察性能下降
4. 组合消融实验验证组件间的交互

### 6.2 超参数保持一致
- 所有消融实验使用**相同的**学习率、batch size、epochs等超参数
- 仅改变要消融的组件相关参数
- 使用相同的随机种子确保可复现性

### 6.3 结果记录
- 每个实验保存独立的`output_dir`
- 记录验证集和测试集的Acc、Precision、Recall、F1
- 保存训练曲线（TensorBoard logs）
- 记录训练时间、参数量等辅助信息

---

## 七、论文中的表述建议

在论文的"消融实验"部分，可以这样组织：

1. **单模态基线**：展示仅使用文本或图像的性能，说明多模态融合的必要性
2. **逐步添加组件**：从最简单的拼接融合开始，逐步添加跨模态注意力、对比学习、对齐损失、自适应门控，展示每个组件的贡献
3. **组件移除实验**：从完整模型开始，逐步移除组件，观察性能下降
4. **组件交互分析**：通过组合消融实验，分析不同组件之间的协同作用

---

## 八、常见问题解答

**Q: 如果只用单模态，跨模态注意力和对比学习确实用不了，那消融实验怎么做？**

A: 消融实验分为两个层次：
- **单模态基线**：测试仅文本或仅图像的性能（这些确实用不了跨模态组件）
- **多模态消融**：在多模态框架内测试各组件的贡献（这些实验都有文本和图像，只是禁用某些融合机制）

**Q: 如何理解"移除跨模态注意力"？**

A: 设置`num_fusion_layers=0`时，文本和图像特征经过各自的编码器后，直接进入融合层，不经过cross-attention交互。但仍然是多模态模型，只是融合方式更简单。

**Q: 对比学习需要两个模态，如果移除对比学习，模型还是多模态吗？**

A: 是的。移除对比学习只是移除了`L_contrastive`损失项，模型仍然同时使用文本和图像特征进行分类，只是不再通过对比学习来对齐两种模态的表示空间。

