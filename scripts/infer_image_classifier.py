"""Run inference with the image-only classifier."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in os.sys.path:  # type: ignore[attr-defined]
    os.sys.path.insert(0, SRC_DIR)  # type: ignore[attr-defined]

from train_image_classifier import ImageClassifier, ImageOnlyDataset, build_datasets
from multimodal.dataset import load_samples
from multimodal.train_utils import create_dataloader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for image-only classifier")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt or checkpoint")
    parser.add_argument("--text_features", required=True, help="Path to features.npy (alignment only)")
    parser.add_argument("--labels_json", required=True, help="Path to labels.json")
    parser.add_argument("--image_json", required=True, help="JSON with image paths")
    parser.add_argument("--image_root", default=None, help="Optional root for image paths")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="outputs/image_only/predictions.json")
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    return parser.parse_args()


def compute_metrics(preds: list[int], labels: list[int], num_classes: int) -> dict[str, float]:
    if not preds:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    preds_t = torch.tensor(preds)
    labels_t = torch.tensor(labels)

    accuracy = (preds_t == labels_t).float().mean().item()

    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for true, pred in zip(labels_t, preds_t):
        confusion[true, pred] += 1

    tp = confusion.diag().float()
    predicted = confusion.sum(dim=0).float().clamp(min=1)
    actual = confusion.sum(dim=1).float().clamp(min=1)

    precision = (tp / predicted).mean().item()
    recall = (tp / actual).mean().item()
    f1 = (2 * tp / (predicted + actual)).mean().item()

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def load_dataset(args: argparse.Namespace) -> tuple[ImageOnlyDataset, dict[str, int]]:
    samples, label_to_id = load_samples(
        text_features_path=args.text_features,
        labels_json_path=args.labels_json,
        image_json_path=args.image_json,
        image_root=args.image_root,
    )
    image_transform = transforms.Compose(
        [
            # Align with training/multimodal: resize to 64x64 before CNN
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]
    )
    dataset = ImageOnlyDataset(samples=samples, image_transform=image_transform)
    return dataset, label_to_id


def load_model(checkpoint: str, num_classes: int, args: argparse.Namespace) -> ImageClassifier:
    model = ImageClassifier(hidden_dim=args.hidden_dim, num_classes=num_classes, dropout=args.dropout)
    device = torch.device(args.device)
    state = torch.load(checkpoint, map_location=device)
    if "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    dataset, label_to_id = load_dataset(args)
    dataloader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    num_classes = len(label_to_id)

    model = load_model(args.checkpoint, num_classes, args)

    predictions: list[dict[str, Any]] = []
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch["label"]
            outputs = model(batch)
            probs = torch.softmax(outputs["logits"], dim=-1)
            score, pred = probs.max(dim=-1)

            all_preds.extend(pred.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            for p, s, l in zip(pred, score, labels):
                predictions.append(
                    {
                        "index": len(predictions),
                        "prediction": id_to_label[int(p)],
                        "confidence": float(s.item()),
                    }
                )

    metrics = compute_metrics(all_preds, all_labels, num_classes)
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"predictions": predictions, "metrics": metrics}, f, indent=2, ensure_ascii=False)

    print(
        f"Accuracy: {metrics['accuracy']:.4f}, Precision: {metrics['precision']:.4f}, "
        f"Recall: {metrics['recall']:.4f}, F1: {metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()

