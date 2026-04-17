"""Train a text-only classifier using precomputed LLM features."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in os.sys.path:  # type: ignore[attr-defined]
    os.sys.path.insert(0, SRC_DIR)  # type: ignore[attr-defined]

from multimodal.train_utils import TrainState, create_dataloader, evaluate, run_epoch, set_seed


@dataclass
class TextSample:
    index: int
    text_feature: np.ndarray
    label_text: str
    label_id: int


class TextOnlyDataset(Dataset):
    def __init__(self, samples: list[TextSample], normalize_text: bool = True) -> None:
        self.samples = samples
        self.normalize_text = normalize_text

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:  # type: ignore[override]
        sample = self.samples[idx]
        text_feature = torch.from_numpy(sample.text_feature.astype(np.float32))
        if self.normalize_text:
            text_feature = F.normalize(text_feature, dim=-1)
        return {
            "text_feature": text_feature,
            "label": torch.tensor(sample.label_id, dtype=torch.long),
        }


def load_text_samples(text_features_path: str, labels_json_path: str) -> tuple[list[TextSample], dict[str, int]]:
    if not os.path.exists(text_features_path):
        raise FileNotFoundError(f"Text features file not found: {text_features_path}")
    if not os.path.exists(labels_json_path):
        raise FileNotFoundError(f"Labels json file not found: {labels_json_path}")

    text_features = np.load(text_features_path)
    with open(labels_json_path, "r", encoding="utf-8") as f:
        labels_payload = json.load(f)

    labels: list[str] = labels_payload["labels"]
    if len(text_features) != len(labels):
        raise ValueError(f"Mismatched text features ({len(text_features)}) and labels ({len(labels)})")

    unique_labels = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}

    samples: list[TextSample] = []
    for idx, (feature, label_text) in enumerate(zip(text_features, labels)):
        samples.append(
            TextSample(
                index=idx,
                text_feature=feature,
                label_text=label_text,
                label_id=label_to_id[label_text],
            )
        )

    return samples, label_to_id


def stratified_split(
    indices: list[int],
    val_size: int,
    dataset: TextOnlyDataset,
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
) -> tuple[Subset, Subset, Optional[Subset], dict[str, int], TextOnlyDataset]:
    samples, label_to_id = load_text_samples(args.text_features, args.labels_json)
    full_dataset = TextOnlyDataset(samples=samples, normalize_text=not args.disable_text_norm)

    total_size = len(full_dataset)
    generator = torch.Generator().manual_seed(args.seed)

    indices = torch.randperm(total_size, generator=generator).tolist()
    train_val_indices = indices
    train_val_size = total_size
    test_dataset: Optional[Subset] = None

    if not args.skip_test_split and args.test_ratio > 0:
        test_size = max(1, int(total_size * args.test_ratio)) if total_size > 10 else max(0, int(total_size * args.test_ratio))
        train_val_size = total_size - test_size
        if test_size == 0 and args.test_ratio > 0 and total_size > 1:
            test_size = 1
            train_val_size = total_size - test_size
        if train_val_size <= 0:
            raise ValueError("Dataset too small after allocating test split.")
        test_indices = train_val_indices[:test_size]
        train_val_indices = train_val_indices[test_size:]
        test_dataset = Subset(full_dataset, test_indices)

    val_size = int(train_val_size * args.val_ratio)
    if val_size == 0 and args.val_ratio > 0 and train_val_size > 1:
        val_size = 1
    train_size = train_val_size - val_size
    if train_size <= 0:
        raise ValueError("Dataset too small after allocating validation split. Reduce val_ratio.")

    train_indices, val_indices = stratified_split(train_val_indices, val_size, full_dataset, generator)
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ValueError("Failed to create non-empty stratified train/val splits. Adjust val_ratio or dataset size.")

    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)

    return train_dataset, val_dataset, test_dataset, label_to_id, full_dataset


class TextClassifier(nn.Module):
    """Text-only classifier matching the text branch of the multimodal model."""
    
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        # Text projection (matching multimodal model)
        self.text_in = nn.Linear(input_dim, hidden_dim)
        self.text_proj = nn.Sequential(
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.text_norm = nn.LayerNorm(hidden_dim)
        
        # Classifier (matching multimodal model's classifier structure)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        text = batch["text_feature"]
        
        # Text projection with residual connection (matching multimodal model)
        text_hidden = self.text_in(text)
        text_emb = self.text_proj(text_hidden) + text_hidden  # Residual connection
        text_emb = self.text_norm(text_emb)
        
        # Classification
        logits = self.classifier(text_emb)
        
        losses: dict[str, torch.Tensor] = {}
        if "label" in batch:
            losses["classification"] = F.cross_entropy(logits, batch["label"])
        total_loss = torch.stack(list(losses.values())).sum() if losses else None
        return {
            "logits": logits,
            "loss": total_loss,
            "loss_components": losses,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train text-only classifier")
    parser.add_argument("--text_features", required=True, help="Path to features.npy")
    parser.add_argument("--labels_json", required=True, help="Path to labels.json")
    parser.add_argument("--output_dir", default="outputs/text_only", help="Directory for checkpoints and logs")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.0)
    parser.add_argument("--skip_test_split", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--disable_text_norm", action="store_true")
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    train_dataset, val_dataset, test_dataset, label_to_id, full_dataset = build_datasets(args)

    with open(os.path.join(args.output_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(label_to_id, f, indent=2, ensure_ascii=False)

    train_loader = create_dataloader(train_dataset, args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = create_dataloader(val_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = (
        create_dataloader(test_dataset, args.batch_size, shuffle=False, num_workers=args.num_workers)
        if test_dataset is not None
        else None
    )

    text_dim = full_dataset.samples[0].text_feature.shape[0]
    num_classes = len(label_to_id)

    model = TextClassifier(text_dim, args.hidden_dim, num_classes, args.dropout)
    device = torch.device(args.device)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if args.use_amp and device.type == "cuda" else None

    state = TrainState()
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))

    for epoch in range(start_epoch, args.epochs):
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            state=state,
            epoch=epoch,
            gradient_clip=None,
            scaler=scaler,
            writer=writer,
            train=True,
            prefix="train",
        )
        val_metrics = evaluate(model, val_loader, device)
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{args.epochs} - "
            f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}, "
            f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}"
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
            },
            checkpoint_path,
        )
        if is_best:
            best_path = os.path.join(args.output_dir, "best_model.pt")
            torch.save(model.state_dict(), best_path)
            print(f"Saved best model to {best_path} with Val Acc {state.best_val_acc:.4f}")

    metrics = {"best_val_acc": state.best_val_acc}
    if test_loader is not None:
        print("Evaluating on held-out test split...")
        test_metrics = evaluate(model, test_loader, device)
        print(f"Test Loss: {test_metrics['loss']:.4f}, Test Acc: {test_metrics['accuracy']:.4f}")
        metrics["test"] = test_metrics
    else:
        print("Skipping internal test evaluation.")

    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

