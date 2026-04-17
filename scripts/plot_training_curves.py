#!/usr/bin/env python3
"""
绘制训练过程中accuracy随epoch变化的曲线图
从checkpoint文件中读取val_accuracy数据

python scripts/accf1plot.py \
    --checkpoint_dir outputs/spe_huatu \
    --output accuracy_curve.svg \
    --title "Validation Metrics Curve"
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


def load_checkpoint_metrics(checkpoint_dir: str) -> Tuple[List[int], List[float], List[float]]:
    """
    从checkpoint目录中加载所有epoch的验证集指标
    
    Returns:
        epochs: epoch列表
        accuracies: accuracy列表
        f1_scores: f1分数列表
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
    accuracies = []
    f1_scores = []
    
    for checkpoint_path in checkpoint_files:
        try:
            # 修复torch.load警告
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            epoch = checkpoint.get("epoch", 0) + 1  # checkpoint中保存的是0-based，显示时用1-based
            val_acc = checkpoint.get("val_accuracy", None)
            val_f1 = checkpoint.get("val_f1", None)
            
            if val_acc is not None:
                epochs.append(epoch)
                accuracies.append(val_acc)
                f1_scores.append(val_f1 if val_f1 is not None else None)
            else:
                print(f"Warning: {os.path.basename(checkpoint_path)} does not contain val_accuracy")
        except Exception as e:
            print(f"Warning: Failed to load {os.path.basename(checkpoint_path)}: {e}")
            continue
    
    return epochs, accuracies, f1_scores


def _plot_training_on_axis(
    ax,
    epochs: List[int],
    accuracies: List[float],
    f1_scores: List[float],
    title: str = "Validation Metrics Curve",
    shift_f1: bool = False,
):
    """在给定坐标轴上绘制 acc / F1 曲线（不负责创建/保存 figure）"""
    # 筛选每5个epoch的点
    epochs_filtered = []
    accuracies_filtered = []
    f1_filtered = []
    
    for epoch, acc, f1 in zip(epochs, accuracies, f1_scores):
        # 每5个epoch记录一个点，或者第一个点，或者最后一个点
        if epoch % 5 == 0 or epoch == epochs[0] or epoch == epochs[-1]:
            epochs_filtered.append(epoch)
            accuracies_filtered.append(acc)
            f1_filtered.append(f1 if f1 is not None else None)
    
    # 绘制accuracy曲线
    ax.plot(
        epochs_filtered,
        accuracies_filtered,
        marker='o',
        linestyle='-',
        linewidth=1.8,
        markersize=7,
        color='#2E86AB',
        markeredgecolor='white',
        markeredgewidth=1.2,
        label='Acc',
        zorder=2,
        alpha=0.9
    )
    
    # 绘制f1曲线（下移0.01以便区分）
    if any(f is not None for f in f1_filtered):
        valid_f1 = [(e, f) for e, f in zip(epochs_filtered, f1_filtered) if f is not None]
        if valid_f1:
            f1_epochs, f1_values = zip(*valid_f1)
            # 根据需要选择是否将 F1 下移 0.01 以便与 acc 区分
            if shift_f1:
                f1_values_to_plot = [f - 0.01 for f in f1_values]
            else:
                f1_values_to_plot = list(f1_values)
            ax.plot(
                f1_epochs,
                f1_values_to_plot,
                marker='s',
                linestyle='-',
                linewidth=1.8,
                markersize=7,
                color='#A23B72',
                markeredgecolor='white',
                markeredgewidth=1.2,
                label='F1',
                zorder=2,
                alpha=0.9
            )
    
    # 设置坐标轴（字体风格与 loss 曲线图保持一致）
    ax.set_xlabel('epoch', fontsize=16, fontweight='bold', fontname='serif')
    # 纵轴标签（acc 和 f1 的综合指标）
    ax.set_ylabel('Score', fontsize=16, fontweight='bold', fontname='serif')
    # 标题稍微上移，留出和折线图的距离
    ax.set_title(title, fontsize=18, fontweight='bold', fontname='serif', pad=15)
    
    # 设置x轴：0-85（向外延申一点），每10一个刻度，去除小刻度
    max_epoch = max(epochs) if epochs else 80
    ax.set_xlim(0, max_epoch + 5)  # 向右延申5个单位
    ax.set_xticks(range(0, max_epoch + 1, 10))
    ax.tick_params(axis='x', labelsize=14, width=1.5, length=5)
    
    # 设置y轴：0.4-1，每0.1一个主刻度，每0.05一个小刻度
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks(np.arange(0.4, 1.05, 0.1))  # 主刻度
    ax.set_yticks(np.arange(0.4, 1.0, 0.05), minor=True)  # 小刻度
    ax.tick_params(axis='y', labelsize=14, width=1.5, length=5)
    ax.tick_params(axis='y', which='minor', length=3, width=1)
    
    # 添加网格
    ax.grid(True, which='major', linestyle='-', linewidth=1, alpha=0.3)
    ax.grid(True, which='minor', linestyle='--', linewidth=0.5, alpha=0.2)
    
    # 图例放在右下角，显示acc和f1
    ax.legend(loc='lower right', fontsize=16, framealpha=0.9, handlelength=1.5)
    

def plot_training_curves(
    epochs: List[int],
    accuracies: List[float],
    f1_scores: List[float],
    output_path: str = "training_curves.png",
    title: str = "Validation Metrics Curve"
):
    """
    绘制单个数据集的 acc 和 f1 曲线图
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    # 单图模式保留原来的效果：F1 下移 0.01
    _plot_training_on_axis(ax, epochs, accuracies, f1_scores, title, shift_f1=True)

    # 调整布局
    plt.tight_layout()
    
    # 保存为矢量图（SVG格式）
    if not output_path.endswith('.svg') and not output_path.endswith('.pdf'):
        # 如果用户没有指定矢量格式，自动改为SVG
        output_path = output_path.rsplit('.', 1)[0] + '.svg'
    
    plt.savefig(output_path, format='svg', bbox_inches='tight', dpi=300)
    print(f"Training curves saved to {output_path}")
    
    # 显示图片（如果在交互式环境中）
    # plt.show()


def plot_training_curves_two(
    epochs1: List[int],
    accuracies1: List[float],
    f1_scores1: List[float],
    epochs2: List[int],
    accuracies2: List[float],
    f1_scores2: List[float],
    output_path: str = "training_curves_two.png",
    title1: str = "Dataset 1",
    title2: str = "Dataset 2",
):
    """
    绘制两个数据集的 acc / f1 曲线图，横向并排成一张图。
    - 左图：F1 不下移
    - 右图：F1 下移 0.01 以便与 Acc 区分
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)

    # 左图：保持 F1 原始位置
    _plot_training_on_axis(axes[0], epochs1, accuracies1, f1_scores1, title1, shift_f1=False)
    # 右图：仅右侧图的 F1 下移 0.01
    _plot_training_on_axis(axes[1], epochs2, accuracies2, f1_scores2, title2, shift_f1=True)

    # 保留右侧 y 轴刻度标签
    axes[1].tick_params(axis='y', labelleft=True)

    plt.tight_layout()
    # 横向稍微分开一点
    fig.subplots_adjust(wspace=0.15)

    if not output_path.endswith('.svg') and not output_path.endswith('.pdf'):
        output_path = output_path.rsplit('.', 1)[0] + '.svg'

    plt.savefig(output_path, format='svg', bbox_inches='tight', dpi=300)
    print(f"Two-dataset training curves saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="绘制训练曲线图")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        required=True,
        help="包含checkpoint文件的目录路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="training_curves.png",
        help="输出图片路径（默认: training_curves.png）"
    )
    parser.add_argument(
        "--title",
        type=str,
        default="Validation Accuracy Curve",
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
    epochs1, accuracies1, f1_scores1 = load_checkpoint_metrics(args.checkpoint_dir)
    
    if not epochs1:
        raise ValueError(f"No valid checkpoints found in {args.checkpoint_dir}")
    
    print(f"Loaded {len(epochs1)} checkpoints (dataset 1)")
    print(f"Epochs (dataset 1): {min(epochs1)} - {max(epochs1)}")
    print(f"Accuracy range (dataset 1): {min(accuracies1):.4f} - {max(accuracies1):.4f}")
    
    # 检查f1是否存在
    valid_f1_1 = [f for f in f1_scores1 if f is not None]
    if valid_f1_1:
        print(f"F1 range (dataset 1): {min(valid_f1_1):.4f} - {max(valid_f1_1):.4f}")
    
    if args.checkpoint_dir2 is None:
        # 单数据集模式
        plot_training_curves(epochs1, accuracies1, f1_scores1, args.output, args.title)
        
        print("\n=== Training Statistics (Dataset 1) ===")
        print(f"Final Accuracy: {accuracies1[-1]:.4f}")
        print(f"Best Accuracy: {max(accuracies1):.4f} (Epoch {epochs1[accuracies1.index(max(accuracies1))]})")
        print(f"Initial Accuracy: {accuracies1[0]:.4f}")
        print(f"Accuracy Improvement: {max(accuracies1) - accuracies1[0]:.4f} ({((max(accuracies1) - accuracies1[0]) / accuracies1[0] * 100):.2f}%)")
        
        if valid_f1_1:
            print(f"\nFinal F1: {valid_f1_1[-1]:.4f}")
            print(f"Best F1: {max(valid_f1_1):.4f} (Epoch {epochs1[f1_scores1.index(max(valid_f1_1))]})")
    else:
        # 双数据集模式
        if not os.path.isdir(args.checkpoint_dir2):
            raise ValueError(f"Checkpoint directory not found: {args.checkpoint_dir2}")
        
        print(f"\nLoading checkpoints from second dataset: {args.checkpoint_dir2}...")
        epochs2, accuracies2, f1_scores2 = load_checkpoint_metrics(args.checkpoint_dir2)
        
        if not epochs2:
            raise ValueError(f"No valid checkpoints found in {args.checkpoint_dir2}")
        
        print(f"Loaded {len(epochs2)} checkpoints (dataset 2)")
        print(f"Epochs (dataset 2): {min(epochs2)} - {max(epochs2)}")
        print(f"Accuracy range (dataset 2): {min(accuracies2):.4f} - {max(accuracies2):.4f}")
        
        valid_f1_2 = [f for f in f1_scores2 if f is not None]
        if valid_f1_2:
            print(f"F1 range (dataset 2): {min(valid_f1_2):.4f} - {max(valid_f1_2):.4f}")
        
        title2 = args.title2 if args.title2 is not None else args.title
        plot_training_curves_two(
            epochs1,
            accuracies1,
            f1_scores1,
            epochs2,
            accuracies2,
            f1_scores2,
            args.output,
            args.title,
            title2,
        )
        
        print("\n=== Training Statistics (Dataset 1) ===")
        print(f"Final Accuracy: {accuracies1[-1]:.4f}")
        print(f"Best Accuracy: {max(accuracies1):.4f} (Epoch {epochs1[accuracies1.index(max(accuracies1))]})")
        print(f"Initial Accuracy: {accuracies1[0]:.4f}")
        print(f"Accuracy Improvement: {max(accuracies1) - accuracies1[0]:.4f} ({((max(accuracies1) - accuracies1[0]) / accuracies1[0] * 100):.2f}%)")
        
        if valid_f1_1:
            print(f"\nFinal F1: {valid_f1_1[-1]:.4f}")
            print(f"Best F1: {max(valid_f1_1):.4f} (Epoch {epochs1[f1_scores1.index(max(valid_f1_1))]})")
        
        print("\n=== Training Statistics (Dataset 2) ===")
        print(f"Final Accuracy: {accuracies2[-1]:.4f}")
        print(f"Best Accuracy: {max(accuracies2):.4f} (Epoch {epochs2[accuracies2.index(max(accuracies2))]})")
        print(f"Initial Accuracy: {accuracies2[0]:.4f}")
        print(f"Accuracy Improvement: {max(accuracies2) - accuracies2[0]:.4f} ({((max(accuracies2) - accuracies2[0]) / accuracies2[0] * 100):.2f}%)")
        
        if valid_f1_2:
            print(f"\nFinal F1: {valid_f1_2[-1]:.4f}")
            print(f"Best F1: {max(valid_f1_2):.4f} (Epoch {epochs2[f1_scores2.index(max(valid_f1_2))]})")


if __name__ == "__main__":
    main()

