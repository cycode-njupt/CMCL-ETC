#!/usr/bin/env python3
"""
绘制训练过程中loss随epoch变化的曲线图
从checkpoint文件中读取train_loss和val_loss数据

python scripts/plot_loss.py \
    --checkpoint_dir outputs/spe_huatu \
    --output loss_spe.svg \
    --title "Training Loss Curve"
"""

import argparse
import os
import json
import glob
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple

# 设置中文字体（如果需要显示中文）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def load_checkpoint_losses(checkpoint_dir: str) -> Tuple[List[int], List[float], List[float]]:
    """
    从checkpoint目录中加载所有epoch的loss
    
    Returns:
        epochs: epoch列表
        train_losses: 训练集loss列表
        val_losses: 验证集loss列表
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
        import re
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
    train_losses = []
    val_losses = []
    
    for checkpoint_path in checkpoint_files:
        try:
            # 修复torch.load警告
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            epoch = checkpoint.get("epoch", 0) + 1  # checkpoint中保存的是0-based，显示时用1-based
            train_loss = checkpoint.get("train_loss", None)
            val_loss = checkpoint.get("val_loss", None)
            
            if train_loss is not None or val_loss is not None:
                epochs.append(epoch)
                train_losses.append(train_loss if train_loss is not None else None)
                val_losses.append(val_loss if val_loss is not None else None)
            else:
                print(f"Warning: {os.path.basename(checkpoint_path)} does not contain loss data")
        except Exception as e:
            print(f"Warning: Failed to load {os.path.basename(checkpoint_path)}: {e}")
            continue
    
    return epochs, train_losses, val_losses


def _plot_loss_on_axis(
    ax,
    epochs: List[int],
    train_losses: List[float],
    val_losses: List[float],
    title: str = "Training Loss Curve",
):
    """在给定的坐标轴上绘制一张 loss 曲线图（不负责创建/保存 figure）"""
    # 筛选每5个epoch的点
    epochs_filtered = []
    train_losses_filtered = []
    val_losses_filtered = []
    
    for epoch, train_loss, val_loss in zip(epochs, train_losses, val_losses):
        # 每5个epoch记录一个点，或者第一个点，或者最后一个点
        if epoch % 5 == 0 or epoch == epochs[0] or epoch == epochs[-1]:
            epochs_filtered.append(epoch)
            train_losses_filtered.append(train_loss if train_loss is not None else None)
            val_losses_filtered.append(val_loss if val_loss is not None else None)
    
    # 绘制训练集loss曲线（科研风格配色：深绿色）
    if any(tl is not None for tl in train_losses_filtered):
        valid_train = [(e, tl) for e, tl in zip(epochs_filtered, train_losses_filtered) if tl is not None]
        if valid_train:
            train_epochs, train_values = zip(*valid_train)
            ax.plot(
                train_epochs,
                train_values,
                marker='o',
                linestyle='-',
                linewidth=1.8,
                markersize=7,
                color='#2D5016',  # 深绿色（科研风格）
                markeredgecolor='white',
                markeredgewidth=1.2,
                label='Train',
                zorder=2,
                alpha=0.9
            )
    
    # 绘制验证集loss曲线（科研风格配色：深橙色/棕色）
    if any(vl is not None for vl in val_losses_filtered):
        valid_val = [(e, vl) for e, vl in zip(epochs_filtered, val_losses_filtered) if vl is not None]
        if valid_val:
            val_epochs, val_values = zip(*valid_val)
            ax.plot(
                val_epochs,
                val_values,
                marker='s',
                linestyle='-',
                linewidth=1.8,
                markersize=7,
                color='#B85C38',  # 深橙色/棕色（科研风格）
                markeredgecolor='white',
                markeredgewidth=1.2,
                label='Val',
                zorder=2,
                alpha=0.9
            )
    
    # 设置坐标轴（使用 Times New Roman 字体）
    ax.set_xlabel('epoch', fontsize=16, fontweight='bold', fontname='serif')
    # 在纵轴旁加上 Loss 标签
    ax.set_ylabel('Loss', fontsize=16, fontweight='bold', fontname='serif')
    # 在图的上方显示数据集名称（由 title 参数传入），并与折线图保持一定距离
    ax.set_title(title, fontsize=18, fontweight='bold', fontname='serif', pad=15)
    
    # 设置x轴：0-85（向外延申一点），每10一个刻度，去除小刻度
    max_epoch = max(epochs) if epochs else 80
    ax.set_xlim(0, max_epoch + 5)  # 向右延申5个单位
    ax.set_xticks(range(0, max_epoch + 1, 10))
    ax.tick_params(axis='x', labelsize=14, width=1.5, length=5)
    
    # 设置y轴：0-4，每0.5一个主刻度，每0.25一个小刻度
    ax.set_ylim(0, 4.0)
    ax.set_yticks(np.arange(0, 4.1, 0.5))  # 主刻度：0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0
    ax.set_yticks(np.arange(0, 4.0, 0.25), minor=True)  # 小刻度：每0.25一个
    ax.tick_params(axis='y', labelsize=14, width=1.5, length=5)
    ax.tick_params(axis='y', which='minor', length=3, width=1)
    
    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=1, alpha=0.3)
    ax.grid(True, which='minor', linestyle='--', linewidth=0.5, alpha=0.2)
    
    # 图例放在右上角
    ax.legend(loc='upper right', fontsize=16, framealpha=0.9, handlelength=1.5)


def plot_loss_curves(
    epochs: List[int],
    train_losses: List[float],
    val_losses: List[float],
    output_path: str = "loss_curves.png",
    title: str = "Training Loss Curve"
):
    """
    绘制单个数据集的 loss 曲线图
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    _plot_loss_on_axis(ax, epochs, train_losses, val_losses, title)

    plt.tight_layout()

    # 保存为矢量图（SVG格式）
    if not output_path.endswith('.svg') and not output_path.endswith('.pdf'):
        output_path = output_path.rsplit('.', 1)[0] + '.svg'

    plt.savefig(output_path, format='svg', bbox_inches='tight', dpi=300)
    print(f"Loss curves saved to {output_path}")
    # plt.show()


def plot_loss_curves_two(
    epochs1: List[int],
    train_losses1: List[float],
    val_losses1: List[float],
    epochs2: List[int],
    train_losses2: List[float],
    val_losses2: List[float],
    output_path: str = "loss_curves_two.png",
    title1: str = "Dataset 1",
    title2: str = "Dataset 2",
):
    """
    绘制两个数据集的 loss 曲线图，横向并排成一张图。
    每张子图的设计与单图模式保持一致。
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    _plot_loss_on_axis(axes[0], epochs1, train_losses1, val_losses1, title1)
    _plot_loss_on_axis(axes[1], epochs2, train_losses2, val_losses2, title2)
    # 确保右侧子图也显示 y 轴刻度标签
    axes[1].tick_params(axis='y', labelleft=True)

    # 适当拉开左右子图之间的间距，并给标题预留更多上边距
    plt.tight_layout()
    fig.subplots_adjust(wspace=0.15)  # 横向稍微分开一点

    if not output_path.endswith('.svg') and not output_path.endswith('.pdf'):
        output_path = output_path.rsplit('.', 1)[0] + '.svg'

    plt.savefig(output_path, format='svg', bbox_inches='tight', dpi=300)
    print(f"Two-dataset loss curves saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="绘制训练loss曲线图")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="包含checkpoint文件的目录路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="loss_curves.png",
        help="输出图片路径（默认: loss_curves.png）"
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Training Loss Curve",
        help="图表标题（用于单个数据集或左侧子图）"
    )
    parser.add_argument(
        "--checkpoint_dir2",
        type=str,
        default=None,
        help="第二个数据集的 checkpoint 目录（如果提供，则画两张图横向排列）"
    )
    parser.add_argument(
        "--title2",
        type=str,
        default=None,
        help="第二个数据集的标题（用于右侧子图），默认与 --title 相同"
    )
    
    args = parser.parse_args()
    
    # 检查目录是否存在
    if not os.path.isdir(args.checkpoint_dir):
        raise ValueError(f"Checkpoint directory not found: {args.checkpoint_dir}")
    
    # 加载第一个数据集的指标
    print(f"Loading checkpoints from {args.checkpoint_dir}...")
    epochs1, train_losses1, val_losses1 = load_checkpoint_losses(args.checkpoint_dir)

    if not epochs1:
        raise ValueError(f"No valid checkpoints found in {args.checkpoint_dir}")

    print(f"Loaded {len(epochs1)} checkpoints (dataset 1)")
    print(f"Epochs (dataset 1): {min(epochs1)} - {max(epochs1)}")

    valid_train1 = [tl for tl in train_losses1 if tl is not None]
    valid_val1 = [vl for vl in val_losses1 if vl is not None]

    if valid_train1:
        print(f"Train Loss range (dataset 1): {min(valid_train1):.4f} - {max(valid_train1):.4f}")
    if valid_val1:
        print(f"Val Loss range (dataset 1): {min(valid_val1):.4f} - {max(valid_val1):.4f}")

    if args.checkpoint_dir2 is None:
        # 单数据集模式
        plot_loss_curves(epochs1, train_losses1, val_losses1, args.output, args.title)

        print("\n=== Training Statistics (Dataset 1) ===")
        if valid_train1:
            print(f"Final Train Loss: {valid_train1[-1]:.4f}")
            print(f"Best Train Loss: {min(valid_train1):.4f} (Epoch {epochs1[train_losses1.index(min(valid_train1))]})")
            print(f"Initial Train Loss: {valid_train1[0]:.4f}")
        if valid_val1:
            print(f"\nFinal Val Loss: {valid_val1[-1]:.4f}")
            print(f"Best Val Loss: {min(valid_val1):.4f} (Epoch {epochs1[val_losses1.index(min(valid_val1))]})")
            print(f"Initial Val Loss: {valid_val1[0]:.4f}")
    else:
        # 双数据集模式：读取第二个数据集并画并排的两张图
        if not os.path.isdir(args.checkpoint_dir2):
            raise ValueError(f"Checkpoint directory not found: {args.checkpoint_dir2}")

        print(f"\nLoading checkpoints from second dataset: {args.checkpoint_dir2}...")
        epochs2, train_losses2, val_losses2 = load_checkpoint_losses(args.checkpoint_dir2)

        if not epochs2:
            raise ValueError(f"No valid checkpoints found in {args.checkpoint_dir2}")

        print(f"Loaded {len(epochs2)} checkpoints (dataset 2)")
        print(f"Epochs (dataset 2): {min(epochs2)} - {max(epochs2)}")

        valid_train2 = [tl for tl in train_losses2 if tl is not None]
        valid_val2 = [vl for vl in val_losses2 if vl is not None]

        if valid_train2:
            print(f"Train Loss range (dataset 2): {min(valid_train2):.4f} - {max(valid_train2):.4f}")
        if valid_val2:
            print(f"Val Loss range (dataset 2): {min(valid_val2):.4f} - {max(valid_val2):.4f}")

        title2 = args.title2 if args.title2 is not None else args.title
        plot_loss_curves_two(
            epochs1,
            train_losses1,
            val_losses1,
            epochs2,
            train_losses2,
            val_losses2,
            args.output,
            args.title,
            title2,
        )

        print("\n=== Training Statistics (Dataset 1) ===")
        if valid_train1:
            print(f"Final Train Loss: {valid_train1[-1]:.4f}")
            print(f"Best Train Loss: {min(valid_train1):.4f} (Epoch {epochs1[train_losses1.index(min(valid_train1))]})")
            print(f"Initial Train Loss: {valid_train1[0]:.4f}")
        if valid_val1:
            print(f"\nFinal Val Loss: {valid_val1[-1]:.4f}")
            print(f"Best Val Loss: {min(valid_val1):.4f} (Epoch {epochs1[val_losses1.index(min(valid_val1))]})")
            print(f"Initial Val Loss: {valid_val1[0]:.4f}")

        print("\n=== Training Statistics (Dataset 2) ===")
        if valid_train2:
            print(f"Final Train Loss: {valid_train2[-1]:.4f}")
            print(f"Best Train Loss: {min(valid_train2):.4f} (Epoch {epochs2[train_losses2.index(min(valid_train2))]})")
            print(f"Initial Train Loss: {valid_train2[0]:.4f}")
        if valid_val2:
            print(f"\nFinal Val Loss: {valid_val2[-1]:.4f}")
            print(f"Best Val Loss: {min(valid_val2):.4f} (Epoch {epochs2[val_losses2.index(min(valid_val2))]})")
            print(f"Initial Val Loss: {valid_val2[0]:.4f}")


if __name__ == "__main__":
    main()

