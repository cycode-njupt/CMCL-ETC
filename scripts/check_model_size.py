"""检查多模态分类模型的参数量和显存占用"""

import torch
import sys
import os

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from multimodal.model import AdaptiveContrastiveFusionModel, FusionConfig


def count_parameters(model):
    """计算模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def estimate_memory_usage(model, batch_size=32, image_size=64, text_dim=768, use_amp=False):
    """估算显存占用（MB）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # 创建示例输入
    dummy_text = torch.randn(batch_size, text_dim, device=device)
    dummy_image = torch.randn(batch_size, 1, image_size, image_size, device=device)
    dummy_label = torch.randint(0, 10, (batch_size,), device=device)
    
    if use_amp:
        dtype = torch.float16
    else:
        dtype = torch.float32
    
    # 估算各部分的显存占用
    # 1. 模型参数
    param_memory = sum(p.numel() * (2 if use_amp else 4) for p in model.parameters()) / (1024**2)
    
    # 2. 优化器状态（AdamW需要2倍参数显存）
    optimizer_memory = param_memory * 2
    
    # 3. 前向传播激活值
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    
    with torch.no_grad():
        if use_amp:
            with torch.amp.autocast('cuda'):
                _ = model({
                    "text_feature": dummy_text,
                    "image": dummy_image,
                    "label": dummy_label
                })
        else:
            _ = model({
                "text_feature": dummy_text,
                "image": dummy_image,
                "label": dummy_label
            })
    
    forward_memory = torch.cuda.max_memory_allocated() / (1024**2)
    
    # 4. 反向传播（大约是前向的2-3倍）
    backward_memory = forward_memory * 2.5
    
    total_memory = param_memory + optimizer_memory + forward_memory + backward_memory
    
    return {
        "param_memory_mb": param_memory,
        "optimizer_memory_mb": optimizer_memory,
        "forward_memory_mb": forward_memory,
        "backward_memory_mb": backward_memory,
        "total_estimated_mb": total_memory,
        "actual_forward_mb": forward_memory
    }


def main():
    # 示例配置（根据实际使用调整）
    text_dim = 768  # 常见的文本特征维度
    num_classes = 10
    hidden_dim = 512
    batch_size = 32
    
    config = FusionConfig(
        text_input_dim=text_dim,
        hidden_dim=hidden_dim,
        num_heads=4,
        dropout=0.1,
        num_classes=num_classes,
    )
    
    model = AdaptiveContrastiveFusionModel(config)
    
    total_params, trainable_params = count_parameters(model)
    
    print("=" * 60)
    print("模型参数量统计")
    print("=" * 60)
    print(f"总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
    print(f"不可训练参数: {total_params - trainable_params:,}")
    print()
    
    # 打印各模块参数量
    print("=" * 60)
    print("各模块参数量")
    print("=" * 60)
    for name, module in model.named_children():
        module_params = sum(p.numel() for p in module.parameters())
        print(f"{name:30s}: {module_params:>10,} ({module_params/1e6:>6.2f}M)")
    print()
    
    if torch.cuda.is_available():
        print("=" * 60)
        print("显存占用估算 (FP32)")
        print("=" * 60)
        mem_fp32 = estimate_memory_usage(model, batch_size=batch_size, text_dim=text_dim, use_amp=False)
        print(f"模型参数显存:     {mem_fp32['param_memory_mb']:>8.2f} MB")
        print(f"优化器状态显存:   {mem_fp32['optimizer_memory_mb']:>8.2f} MB")
        print(f"前向传播显存:     {mem_fp32['forward_memory_mb']:>8.2f} MB")
        print(f"反向传播显存:     {mem_fp32['backward_memory_mb']:>8.2f} MB")
        print(f"总估算显存:       {mem_fp32['total_estimated_mb']:>8.2f} MB")
        print()
        
        print("=" * 60)
        print("显存占用估算 (FP16/AMP)")
        print("=" * 60)
        mem_fp16 = estimate_memory_usage(model, batch_size=batch_size, text_dim=text_dim, use_amp=True)
        print(f"模型参数显存:     {mem_fp16['param_memory_mb']:>8.2f} MB")
        print(f"优化器状态显存:   {mem_fp16['optimizer_memory_mb']:>8.2f} MB")
        print(f"前向传播显存:     {mem_fp16['forward_memory_mb']:>8.2f} MB")
        print(f"反向传播显存:     {mem_fp16['backward_memory_mb']:>8.2f} MB")
        print(f"总估算显存:       {mem_fp16['total_estimated_mb']:>8.2f} MB")
        print()
        
        print("=" * 60)
        print("显存节省 (使用AMP)")
        print("=" * 60)
        print(f"显存节省: {(mem_fp32['total_estimated_mb'] - mem_fp16['total_estimated_mb']):>8.2f} MB")
        print(f"节省比例: {((mem_fp32['total_estimated_mb'] - mem_fp16['total_estimated_mb']) / mem_fp32['total_estimated_mb'] * 100):>7.2f}%")
    else:
        print("未检测到CUDA，跳过显存估算")
    
    print()
    print("=" * 60)
    print("为什么显存占用低？")
    print("=" * 60)
    print("1. 模型规模小：这是一个轻量级的多模态融合模型")
    print("   - LightCNN只有3层卷积，通道数较少（32->64->128）")
    print("   - 图像输入尺寸小（64x64灰度图）")
    print("   - 隐藏维度适中（512）")
    print()
    print("2. 如果使用了 --use_amp：混合精度训练可节省约50%显存")
    print()
    print("3. 批处理大小：默认batch_size=32，如果数据集较小，实际可能更小")
    print()
    print("4. 文本特征已预提取：不需要加载大语言模型，只使用特征向量")


if __name__ == "__main__":
    main()

