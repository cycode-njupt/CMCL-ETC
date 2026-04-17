"""Multimodal traffic classification training script.

This script expects text features extracted by ``scripts/extract_features.py`` and
image paths stored in ``train_without_text.json``. It implements the
Adaptive Contrastive Learning Enhanced Multimodal Fusion Network (ACLE-MFN).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Optional

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from multimodal.dataset import (
    MultimodalSample,
    MultimodalTrafficDataset,
    RandomPatchMasking,
    load_samples,
)
from multimodal.model import AdaptiveContrastiveFusionModel, FusionConfig
from multimodal.train_utils import TrainState, create_dataloader, evaluate, run_epoch, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multimodal traffic classifier")
    parser.add_argument("--text_features", required=True, help="Path to features.npy produced by extract_features.py")
    parser.add_argument("--labels_json", required=True, help="Path to labels.json produced by extract_features.py")
    parser.add_argument("--image_json", required=True, help="Path to train_without_text.json with image paths")
    parser.add_argument("--image_root", default=None, help="Optional root directory for image paths")
    parser.add_argument("--output_dir", default="outputs/multimodal", help="Directory for checkpoints and logs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation ratio from training data")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test ratio from the full dataset")
    parser.add_argument(
        "--skip_test_split",
        action="store_true",
        help="Do not split out a test set (useful when an external test set will be evaluated separately)",
    )
    parser.add_argument(
        "--few_shot_ratio",
        type=float,
        default=None,
        help="Few-shot experiment ratio: 0.1 (10%%), 0.3 (30%%), 0.5 (50%%), or 1.0 (100%%, full dataset). "
        "When set, samples are stratified by class before sampling. Must be between 0.0 and 1.0.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num_fusion_layers", type=int, default=1, help="Number of cross-attention fusion layers")
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--lambda_contrastive", type=float, default=0.1)
    parser.add_argument("--lambda_align", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument(
        "--use_class_weights",
        action="store_true",
        help="Use inverse-frequency class weights in the classification loss",
    )
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--use_amp", action="store_true", help="Use mixed precision training")
    parser.add_argument("--resume", default=None, help="Path to checkpoint.pt for resuming")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Ablation study parameters
    parser.add_argument("--disable_adaptive_gating", action="store_true", help="Disable adaptive gating network (use fixed weights or concat-only)")
    parser.add_argument("--use_fixed_weights", action="store_true", help="Use fixed weight fusion instead of adaptive gating")
    parser.add_argument("--fixed_alpha", type=float, default=0.5, help="Fixed weight for text modality (when use_fixed_weights=True)")
    parser.add_argument("--fixed_beta", type=float, default=0.5, help="Fixed weight for image modality (when use_fixed_weights=True)")
    args = parser.parse_args()
    
    # Validate few_shot_ratio
    if args.few_shot_ratio is not None:
        if not (0.0 < args.few_shot_ratio <= 1.0):
            raise ValueError(f"few_shot_ratio must be between 0.0 and 1.0, got {args.few_shot_ratio}")
    
    return args


def compute_class_weights(samples: list[MultimodalSample], num_classes: int) -> list[float]:
    counts = torch.zeros(num_classes, dtype=torch.float64)
    for sample in samples:
        label_id = sample.label_id
        counts[label_id] += 1
    counts = torch.where(counts == 0, torch.ones_like(counts), counts)
    weights = counts.sum() / (num_classes * counts)
    return weights.tolist()


def stratified_sample_by_ratio(
    indices: list[int],
    ratio: float,
    dataset: MultimodalTrafficDataset,
    generator: torch.Generator,
) -> list[int]:
    """Stratified sampling: sample the specified ratio from each class evenly.
    
    Args:
        indices: List of sample indices to sample from
        ratio: Sampling ratio (e.g., 0.1 for 10%)
        dataset: Dataset containing samples with label_id
        generator: Random generator for reproducibility
        
    Returns:
        List of sampled indices, maintaining class balance
    """
    if ratio >= 1.0 or len(indices) == 0:
        return indices
    
    # Group indices by label
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx in indices:
        label = dataset.samples[idx].label_id
        label_to_indices[label].append(idx)
    
    sampled_indices: list[int] = []
    for label, label_indices in label_to_indices.items():
        # Calculate how many samples to take from this class
        num_samples = max(1, int(len(label_indices) * ratio))
        num_samples = min(num_samples, len(label_indices))
        
        # Randomly shuffle and take the first num_samples
        if len(label_indices) > 1:
            order = torch.randperm(len(label_indices), generator=generator).tolist()
            shuffled = [label_indices[idx] for idx in order]
        else:
            shuffled = label_indices
        
        sampled_indices.extend(shuffled[:num_samples])
    
    return sampled_indices


def stratified_train_val_split(
    indices: list[int],
    val_size: int,
    dataset: MultimodalTrafficDataset,
    generator: torch.Generator,
) -> tuple[list[int], list[int]]:
    if val_size <= 0 or len(indices) == 0:
        return indices, []

    total = len(indices)
    label_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx in indices:
        label = dataset.samples[idx].label_id
        label_to_indices[label].append(idx)

    val_counts: dict[int, int] = {}
    remainders: list[tuple[float, int]] = []
    allocated = 0
    for label, label_indices in label_to_indices.items():
        expected = len(label_indices) * val_size / total
        count = int(expected)
        val_counts[label] = min(count, len(label_indices))
        remainders.append((expected - count, label))
        allocated += val_counts[label]

    remainders.sort(key=lambda x: x[0], reverse=True)
    i = 0
    while allocated < val_size and i < len(remainders):
        label = remainders[i][1]
        if val_counts[label] < len(label_to_indices[label]):
            val_counts[label] += 1
            allocated += 1
        i += 1

    train_indices: list[int] = []
    val_indices: list[int] = []
    for label, label_indices in label_to_indices.items():
        if len(label_indices) > 1:
            order = torch.randperm(len(label_indices), generator=generator).tolist()
            shuffled = [label_indices[idx] for idx in order]
        else:
            shuffled = label_indices
        k = val_counts[label]
        val_indices.extend(shuffled[:k])
        train_indices.extend(shuffled[k:])

    return train_indices, val_indices


def build_datasets(
    args: argparse.Namespace,
) -> tuple[
    MultimodalTrafficDataset,
    MultimodalTrafficDataset,
    Optional[MultimodalTrafficDataset],
    dict[str, int],
    MultimodalTrafficDataset,
]:
    samples, label_to_id = load_samples(
        text_features_path=args.text_features,
        labels_json_path=args.labels_json,
        image_json_path=args.image_json,
        image_root=args.image_root,
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            RandomPatchMasking(prob=0.5),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )

    full_dataset = MultimodalTrafficDataset(samples=samples, image_transform=eval_transform)

    total_size = len(full_dataset)
    generator = torch.Generator().manual_seed(args.seed)

    test_dataset: Optional[MultimodalTrafficDataset] = None
    train_val_indices = list(range(total_size))
    permuted = torch.randperm(total_size, generator=generator).tolist()
    train_val_indices = permuted
    train_val_size = total_size

    if not args.skip_test_split and args.test_ratio > 0:
        test_size = max(1, int(total_size * args.test_ratio)) if total_size > 10 else max(0, int(total_size * args.test_ratio))
        train_val_size = total_size - test_size
        if test_size == 0 and args.test_ratio > 0 and total_size > 1:
            test_size = 1
            train_val_size = total_size - test_size
        if train_val_size <= 0:
            raise ValueError("Dataset too small after allocating test split. Reduce test_ratio or skip test split.")
        test_indices = train_val_indices[:test_size]
        train_val_indices = train_val_indices[test_size:]
        train_val_size = len(train_val_indices)
        test_samples = [full_dataset.samples[idx] for idx in test_indices]
        test_dataset = MultimodalTrafficDataset(samples=test_samples, image_transform=eval_transform)

    # Apply few-shot sampling if specified (stratified by class)
    # This happens before train/val split, so validation set is also from the sampled data
    if args.few_shot_ratio is not None and args.few_shot_ratio < 1.0:
        print(f"Applying few-shot sampling: {args.few_shot_ratio * 100:.0f}% of training data (stratified by class)")
        original_size = len(train_val_indices)
        train_val_indices = stratified_sample_by_ratio(
            train_val_indices, args.few_shot_ratio, full_dataset, generator
        )
        train_val_size = len(train_val_indices)
        print(f"Sampled {train_val_size} samples from {original_size} (ratio: {train_val_size/original_size:.2%})")

    val_size = int(train_val_size * args.val_ratio)
    if val_size == 0 and args.val_ratio > 0 and train_val_size > 1:
        val_size = 1
    train_size = train_val_size - val_size
    if train_size <= 0:
        raise ValueError("Dataset too small after allocating validation split. Reduce val_ratio.")

    train_indices, val_indices = stratified_train_val_split(train_val_indices, val_size, full_dataset, generator)
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Failed to create non-empty stratified train/val splits. Adjust val_ratio or dataset size.")

    train_samples = [full_dataset.samples[idx] for idx in train_indices]
    val_samples = [full_dataset.samples[idx] for idx in val_indices]

    train_dataset = MultimodalTrafficDataset(samples=train_samples, image_transform=train_transform)
    val_dataset = MultimodalTrafficDataset(samples=val_samples, image_transform=eval_transform)

    return train_dataset, val_dataset, test_dataset, label_to_id, full_dataset


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    
    # Adjust output directory name to include few-shot ratio if specified
    if args.few_shot_ratio is not None and args.few_shot_ratio < 1.0:
        ratio_str = f"{int(args.few_shot_ratio * 100)}pct"
        if not args.output_dir.endswith(ratio_str):
            args.output_dir = os.path.join(args.output_dir, ratio_str)
    
    os.makedirs(args.output_dir, exist_ok=True)

    train_dataset, val_dataset, test_dataset, label_to_id, full_dataset = build_datasets(args)

    # Print dataset statistics
    print(f"\n{'='*60}")
    print(f"Dataset Statistics:")
    print(f"  Total samples: {len(full_dataset)}")
    print(f"  Training samples: {len(train_dataset)}")
    print(f"  Validation samples: {len(val_dataset)}")
    if test_dataset is not None:
        print(f"  Test samples: {len(test_dataset)}")
    if args.few_shot_ratio is not None and args.few_shot_ratio < 1.0:
        print(f"  Few-shot ratio: {args.few_shot_ratio * 100:.0f}%")
        print(f"  Note: Validation set is split from the {args.few_shot_ratio * 100:.0f}% sampled data")
    print(f"  Number of classes: {len(label_to_id)}")
    print(f"{'='*60}\n")

    with open(os.path.join(args.output_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(label_to_id, f, indent=2, ensure_ascii=False)

    with open(os.path.join(args.output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    train_loader = create_dataloader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = create_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = (
        create_dataloader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        if test_dataset is not None
        else None
    )

    text_dim = full_dataset.samples[0].text_feature.shape[0]
    num_classes = len(label_to_id)

    class_weights = None
    if args.use_class_weights:
        class_weights = compute_class_weights(train_dataset.samples, num_classes)

    # Determine gating strategy for ablation study
    use_adaptive_gating = not args.disable_adaptive_gating and not args.use_fixed_weights
    use_fixed_weights = args.use_fixed_weights
    
    config = FusionConfig(
        text_input_dim=text_dim,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_fusion_layers=args.num_fusion_layers,
        contrastive_temperature=args.temperature,
        lambda_contrastive=args.lambda_contrastive,
        lambda_align=args.lambda_align,
        num_classes=num_classes,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights,
        use_adaptive_gating=use_adaptive_gating,
        use_fixed_weights=use_fixed_weights,
        fixed_alpha=args.fixed_alpha,
        fixed_beta=args.fixed_beta,
    )

    model = AdaptiveContrastiveFusionModel(config)
    device = torch.device(args.device)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    scaler = torch.amp.GradScaler('cuda') if args.use_amp and device.type == "cuda" else None
    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))

    state = TrainState()

    start_epoch = 0
    if args.resume is not None and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from checkpoint {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            state=state,
            epoch=epoch,
            gradient_clip=args.grad_clip,
            scaler=scaler,
            writer=writer,
            train=True,
            prefix="train",
        )

        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        writer.add_scalar("val/loss", val_metrics["loss"], epoch)
        writer.add_scalar("val/accuracy", val_metrics["accuracy"], epoch)
        writer.add_scalar("val/f1", val_metrics["f1"], epoch)
        writer.add_scalar("val/recall", val_metrics["recall"], epoch)
        writer.add_scalar("val/precision", val_metrics["precision"], epoch)

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}, "
            f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}, "
            f"Val F1: {val_metrics['f1']:.4f}, Val Recall: {val_metrics['recall']:.4f}, Val Precision: {val_metrics['precision']:.4f}"
        )

        is_best = val_metrics["accuracy"] > state.best_val_acc
        if is_best:
            state.best_val_acc = val_metrics["accuracy"]

        checkpoint_path = os.path.join(args.output_dir, f"checkpoint_epoch_{epoch + 1}.pt")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "state": state,
                "train_loss": train_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_f1": val_metrics["f1"],
                "val_recall": val_metrics["recall"],
                "val_precision": val_metrics["precision"],
            },
            checkpoint_path,
        )
        if is_best:
            best_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"Saved new best model with Val Acc {state.best_val_acc:.4f} to {best_path}")

    metrics_payload: dict[str, dict[str, float] | float] = {"best_val_acc": state.best_val_acc}

    if test_loader is not None:
        print("Evaluating on test set...")
        test_metrics = evaluate(model, test_loader, device)
        print(f"Test Loss: {test_metrics['loss']:.4f}, Test Acc: {test_metrics['accuracy']:.4f}")
        metrics_payload["test"] = test_metrics
    else:
        print("Skipping test set evaluation (no test split).")

    metrics_path = os.path.join(args.output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"Evaluation metrics saved to {metrics_path}")


if __name__ == "__main__":
    train(parse_args())

