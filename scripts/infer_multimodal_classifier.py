"""Run inference with a trained ACLE-MFN model."""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from multimodal.dataset import MultimodalTrafficDataset, load_samples
from multimodal.model import AdaptiveContrastiveFusionModel, FusionConfig
from multimodal.train_utils import create_dataloader


def compute_classification_metrics(
    preds: list[int],
    labels: list[int],
    num_classes: int,
    id_to_label: dict[int, str] | None = None,
) -> dict[str, object]:
    if len(preds) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "per_class": [],
        }

    preds_tensor = torch.tensor(preds)
    labels_tensor = torch.tensor(labels)

    accuracy = (preds_tensor == labels_tensor).float().mean().item()

    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for true_label, pred_label in zip(labels_tensor, preds_tensor):
        confusion[true_label, pred_label] += 1

    true_positive = confusion.diag().float()
    predicted_positive = confusion.sum(dim=0).float().clamp(min=1)
    actual_positive = confusion.sum(dim=1).float().clamp(min=1)

    precision_per_class = true_positive / predicted_positive
    recall_per_class = true_positive / actual_positive
    f1_per_class = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class).clamp(
        min=1e-12
    )
    acc_per_class = true_positive / actual_positive

    per_class_stats: list[dict[str, object]] = []
    for cls_idx in range(num_classes):
        per_class_stats.append(
            {
                "class_id": int(cls_idx),
                "label": id_to_label.get(cls_idx, str(cls_idx)) if id_to_label is not None else str(cls_idx),
                "count": int(actual_positive[cls_idx].item()),
                "correct": int(true_positive[cls_idx].item()),
                "accuracy": float(acc_per_class[cls_idx].item()),
                "precision": float(precision_per_class[cls_idx].item()),
                "recall": float(recall_per_class[cls_idx].item()),
                "f1": float(f1_per_class[cls_idx].item()),
            }
        )

    return {
        "accuracy": accuracy,
        "precision": precision_per_class.mean().item(),
        "recall": recall_per_class.mean().item(),
        "f1": f1_per_class.mean().item(),
        "per_class": per_class_stats,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for multimodal classifier")
    parser.add_argument("--checkpoint", required=True, help="Path to best_model.pt or checkpoint file")
    parser.add_argument("--text_features", required=True, help="Path to features.npy")
    parser.add_argument("--labels_json", required=False, help="Optional labels.json (for consistent ordering)")
    parser.add_argument("--image_json", required=True, help="JSON file containing image paths")
    parser.add_argument("--image_root", default=None, help="Optional root folder for images")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default="outputs/multimodal/predictions.json")
    # Model hyperparameters (must match training configuration)
    parser.add_argument("--hidden_dim", type=int, default=512, help="Hidden dimension used during training")
    parser.add_argument("--num_heads", type=int, default=4, help="Number of attention heads used during training")
    parser.add_argument(
        "--num_fusion_layers", type=int, default=1, help="Number of cross-attention fusion layers used during training"
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout rate used during training")
    parser.add_argument(
        "--temperature", type=float, default=0.07, help="Contrastive temperature used during training"
    )
    parser.add_argument(
        "--lambda_contrastive",
        type=float,
        default=0.1,
        help="Contrastive loss weight used during training",
    )
    parser.add_argument(
        "--lambda_align",
        type=float,
        default=0.0,
        help="Alignment loss weight used during training",
    )
    # Ablation study parameters (must match training configuration)
    parser.add_argument(
        "--disable_adaptive_gating",
        action="store_true",
        help="Disable adaptive gating (used during training)",
    )
    parser.add_argument(
        "--use_fixed_weights",
        action="store_true",
        help="Use fixed weight fusion (used during training)",
    )
    parser.add_argument(
        "--fixed_alpha",
        type=float,
        default=0.5,
        help="Fixed weight for text modality (when use_fixed_weights=True)",
    )
    parser.add_argument(
        "--fixed_beta",
        type=float,
        default=0.5,
        help="Fixed weight for image modality (when use_fixed_weights=True)",
    )
    return parser.parse_args()


def load_model(
    checkpoint_path: str,
    text_dim: int,
    num_classes: int,
    device: torch.device,
    hidden_dim: int,
    num_heads: int,
    dropout: float,
    num_fusion_layers: int,
    temperature: float,
    lambda_contrastive: float,
    lambda_align: float,
    use_adaptive_gating: bool = True,
    use_fixed_weights: bool = False,
    fixed_alpha: float = 0.5,
    fixed_beta: float = 0.5,
) -> AdaptiveContrastiveFusionModel:
    # Build config that matches training-time hyperparameters
    config = FusionConfig(
        text_input_dim=text_dim,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        dropout=dropout,
        num_fusion_layers=num_fusion_layers,
        contrastive_temperature=temperature,
        lambda_contrastive=lambda_contrastive,
        lambda_align=lambda_align,
        num_classes=num_classes,
        use_adaptive_gating=use_adaptive_gating,
        use_fixed_weights=use_fixed_weights,
        fixed_alpha=fixed_alpha,
        fixed_beta=fixed_beta,
    )
    model = AdaptiveContrastiveFusionModel(config)
    state_dict = torch.load(checkpoint_path, map_location=device)
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    samples, label_to_id = load_samples(
        text_features_path=args.text_features,
        labels_json_path=args.labels_json or args.text_features.replace("features.npy", "labels.json"),
        image_json_path=args.image_json,
        image_root=args.image_root,
    )

    id_to_label = {idx: label for label, idx in label_to_id.items()}

    dataset = MultimodalTrafficDataset(
        samples=samples,
        image_transform=transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ]),
        normalize_text=True,
    )
    dataloader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    text_dim = dataset.samples[0].text_feature.shape[0]
    num_classes = len(label_to_id)
    
    # Determine gating strategy (must match training configuration)
    use_adaptive_gating = not args.disable_adaptive_gating and not args.use_fixed_weights
    
    model = load_model(
        args.checkpoint,
        text_dim,
        num_classes,
        device,
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        dropout=args.dropout,
        num_fusion_layers=args.num_fusion_layers,
        temperature=args.temperature,
        lambda_contrastive=args.lambda_contrastive,
        lambda_align=args.lambda_align,
        use_adaptive_gating=use_adaptive_gating,
        use_fixed_weights=args.use_fixed_weights,
        fixed_alpha=args.fixed_alpha,
        fixed_beta=args.fixed_beta,
    )

    predictions = []
    all_preds: list[int] = []
    all_labels: list[int] = []
    with torch.no_grad():
        for batch in dataloader:
            labels = batch["label"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "index"}
            outputs = model(inputs)
            probs = torch.softmax(outputs["logits"], dim=-1)
            top_scores, top_indices = probs.max(dim=-1)
            all_preds.extend(top_indices.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            for idx_tensor, pred_idx, score in zip(batch["index"], top_indices, top_scores):
                predictions.append(
                    {
                        "index": int(idx_tensor.item()),
                        "prediction": id_to_label[int(pred_idx.item())],
                        "confidence": float(score.item()),
                    }
                )
    metrics = compute_classification_metrics(all_preds, all_labels, num_classes, id_to_label=id_to_label)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(
            {"predictions": predictions, "metrics": metrics},
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved predictions and metrics to {args.output}")
    print(
        f"Accuracy: {metrics['accuracy']:.4f}, "
        f"Precision (macro): {metrics['precision']:.4f}, "
        f"Recall (macro): {metrics['recall']:.4f}, "
        f"F1 (macro): {metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    main()
