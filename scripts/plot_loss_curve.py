#!/usr/bin/env python3
"""
绘制训练过程中验证集loss随epoch变化的曲线图
从checkpoint文件中读取loss数据
"""

import argparse
import os
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import re

# 设置中文字体（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_checkpoint_losses(checkpoint_dir: str) -> Tuple[List[int], List[float]]:
    """
    从checkpoint目录中加载所有epoch的验证集loss
    
    Returns:
        epochs: epoch列表
        losses: loss列表
    """
    # 检查目录是否存在
    if not os.path.isdir(checkpoint_dir):
        raise ValueError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    
    # 列出目录中的所有文件（用于调试）
    all_files = os.listdir(checkpoint_dir)
    pt_files = [f for f in all_files if f.endswith('.pt')]
    
    # 尝试多种可能的checkpoint命名模式
    patterns = [
        "checkpoint_epoch_*.pt",
        "checkpoint_*.pt",
        "epoch_*.pt",
        "*.pt"  # 最后尝试所有.pt文件
    ]
    
    checkpoint_files = []
    for pattern in patterns:
        checkpoint_pattern = os.path.join(checkpoint_dir, pattern)
        found_files = glob.glob(checkpoint_pattern)
        if found_files:
            checkpoint_files = found_files
            print(f"Found checkpoint files using pattern: {pattern}")
            break
    
    if not checkpoint_files:
        print(f"\nError: No checkpoint files found in {checkpoint_dir}")
        print(f"Directory contents:")
        for f in sorted(all_files):
            print(f"  - {f}")
        print(f"\nPT files found: {len(pt_files)}")
        if pt_files:
            print("PT files:")
            for f in sorted(pt_files):
                print(f"  - {f}")
        raise ValueError(f"No checkpoint files found in {checkpoint_dir}")
    
    # 排序checkpoint文件
    def extract_epoch_num(filepath):
        """从文件路径中提取epoch数字"""
        filename = os.path.basename(filepath)
        # 尝试多种格式
        # checkpoint_epoch_1.pt -> 1
        match = re.search(r'epoch[_\s]*(\d+)', filename, re.IGNORECASE)
        if match:
            return int(match.group(1))
        # checkpoint_1.pt -> 1
        match = re.search(r'(\d+)', filename)
        if match:
            return int(match.group(1))
        return 0
    
    try:
        checkpoint_files = sorted(checkpoint_files, key=extract_epoch_num)
    except Exception as e:
        print(f"Warning: Could not sort checkpoint files by epoch number: {e}")
        checkpoint_files = sorted(checkpoint_files)
    
    print(f"Found {len(checkpoint_files)} checkpoint files")
    
    epochs = []
    losses = []
    
    for checkpoint_path in checkpoint_files:
        try:
            # 修复torch.load警告
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            epoch = checkpoint.get("epoch", 0) + 1  # checkpoint中保存的是0-based，显示时用1-based
            
            # 尝试多种可能的loss字段名
            val_loss = checkpoint.get("val_loss", None)
            if val_loss is None:
                val_loss = checkpoint.get("loss", None)
            if val_loss is None:
                # 检查是否有metrics字典
                metrics = checkpoint.get("val_metrics", checkpoint.get("metrics", None))
                if metrics and isinstance(metrics, dict):
                    val_loss = metrics.get("loss", None)
            
            if val_loss is not None:
                epochs.append(epoch)
                losses.append(float(val_loss))
            else:
                print(f"Warning: {os.path.basename(checkpoint_path)} does not contain val_loss")
        except Exception as e:
            print(f"Warning: Failed to load {os.path.basename(checkpoint_path)}: {e}")
            continue
    
    if not epochs:
        raise ValueError(f"No valid loss data found in checkpoints. "
                        f"Checkpoints may not contain 'val_loss' field. "
                        f"You may need to modify train_multimodal_classifier.py to save val_loss in checkpoints.")
    
    return epochs, losses


def plot_loss_curve(
    epochs: List[int],
    losses: List[float],
    output_path: str = "loss_curve.png",
    title: str = "Validation Loss Curve"
):
    """
    绘制loss曲线图
    
    Args:
        epochs: epoch列表
        losses: loss列表
        output_path: 输出图片路径
        title: 图表标题
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 绘制loss曲线
    ax.plot(
        epochs, 
        losses, 
        marker='o', 
        linestyle='-', 
        linewidth=2, 
        markersize=6,
        color='#E63946', 
        label='Validation Loss',
        alpha=0.8
    )
    
    # 设置坐标轴
    ax.set_xlabel('Epoch', fontsize=14, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # 设置x轴：0-80，每10一个刻度
    max_epoch = max(epochs) if epochs else 80
    ax.set_xlim(0, max_epoch)
    ax.set_xticks(range(0, max_epoch + 1, 10))
    ax.set_xticks(range(0, max_epoch + 1, 1), minor=True)  # 小刻度
    
    # 设置y轴：自动调整范围，但确保从0开始或接近最小值
    min_loss = min(losses)
    max_loss = max(losses)
    loss_range = max_loss - min_loss
    y_min = max(0, min_loss - loss_range * 0.1)  # 留10%的边距
    y_max = max_loss + loss_range * 0.1
    
    ax.set_ylim(y_min, y_max)
    
    # 自动设置y轴刻度
    # 如果loss范围较小，使用更细的刻度
    if loss_range < 1.0:
        major_ticks = np.arange(y_min, y_max + 0.1, 0.1)
        minor_ticks = np.arange(y_min, y_max + 0.05, 0.05)
    elif loss_range < 5.0:
        major_ticks = np.arange(y_min, y_max + 0.5, 0.5)
        minor_ticks = np.arange(y_min, y_max + 0.1, 0.1)
    else:
        major_ticks = np.arange(y_min, y_max + 1, 1)
        minor_ticks = np.arange(y_min, y_max + 0.5, 0.5)
    
    ax.set_yticks(major_ticks)
    ax.set_yticks(minor_ticks, minor=True)
    
    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=0.5, alpha=0.3)
    ax.grid(True, which='minor', linestyle='--', linewidth=0.3, alpha=0.2)
    
    # 添加图例
    ax.legend(loc='best', fontsize=12, framealpha=0.9)
    
    # 标记最低loss点
    min_loss_idx = losses.index(min(losses))
    min_epoch = epochs[min_loss_idx]
    min_loss_val = losses[min_loss_idx]
    ax.plot(min_epoch, min_loss_val, 'r*', markersize=15, label=f'Best (Epoch {min_epoch})')
    ax.annotate(
        f'Best: {min_loss_val:.4f}\n(Epoch {min_epoch})',
        xy=(min_epoch, min_loss_val),
        xytext=(10, 10),
        textcoords='offset points',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
        fontsize=10
    )
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Loss curve saved to {output_path}")
    
    # 显示图片（如果在交互式环境中）
    # plt.show()


def main():
    parser = argparse.ArgumentParser(description="绘制验证集loss曲线图")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="包含checkpoint文件的目录路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="loss_curve.png",
        help="输出图片路径（默认: loss_curve.png）"
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Validation Loss Curve",
        help="图表标题"
    )
    
    args = parser.parse_args()
    
    # 加载指标
    print(f"Loading checkpoints from {args.checkpoint_dir}...")
    epochs, losses = load_checkpoint_losses(args.checkpoint_dir)
    
    if not epochs:
        raise ValueError(f"No valid loss data found in {args.checkpoint_dir}")
    
    print(f"Loaded {len(epochs)} checkpoints")
    print(f"Epochs: {min(epochs)} - {max(epochs)}")
    print(f"Loss range: {min(losses):.4f} - {max(losses):.4f}")
    
    # 绘制曲线
    plot_loss_curve(epochs, losses, args.output, args.title)
    
    # 打印统计信息
    print("\n=== Loss Statistics ===")
    print(f"Final Loss: {losses[-1]:.4f}")
    print(f"Best Loss: {min(losses):.4f} (Epoch {epochs[losses.index(min(losses))]})")
    print(f"Initial Loss: {losses[0]:.4f}")
    print(f"Loss Reduction: {losses[0] - min(losses):.4f} ({((losses[0] - min(losses)) / losses[0] * 100):.2f}%)")


if __name__ == "__main__":
    main()

