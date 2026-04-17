import json
import math
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, List, Dict

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


class RandomPatchMasking:
    """Randomly masks a rectangular patch to simulate missing bytes."""

    def __init__(self, prob: float = 0.5, scale: Tuple[float, float] = (0.02, 0.15)) -> None:
        self.prob = prob
        self.scale = scale

    def __call__(self, img_tensor: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.prob:
            return img_tensor

        _, h, w = img_tensor.shape
        area = h * w
        target_area = torch.empty(1).uniform_(*self.scale).item() * area
        aspect_ratio = torch.empty(1).uniform_(0.3, 3.3).item()

        h_mask = int(round(math.sqrt(target_area * aspect_ratio)))
        w_mask = int(round(math.sqrt(target_area / aspect_ratio)))

        if h_mask < h and w_mask < w:
            top = torch.randint(0, h - h_mask, (1,)).item()
            left = torch.randint(0, w - w_mask, (1,)).item()
            img_tensor[:, top : top + h_mask, left : left + w_mask] = 0

        return img_tensor


@dataclass
class MultimodalSample:
    """Container that stores paths and indices for a single multimodal example."""

    index: int
    text_feature: np.ndarray
    image_path: str
    label_text: str
    label_id: int


class MultimodalTrafficDataset(Dataset):
    """Dataset that returns paired text features and image tensors for traffic classification."""

    def __init__(
        self,
        samples: List[MultimodalSample],
        image_transform: Optional[Callable] = None,
        normalize_text: bool = True,
    ) -> None:
        self.samples = samples
        self.image_transform = image_transform or transforms.Compose(
            [
                # Keep original 40x40 size for traffic images (no resize, no flip)
                # Traffic images have structured layout (IP header + payload), flipping would destroy semantics
                transforms.ToTensor(),
            ]
        )
        self.normalize_text = normalize_text

    def __len__(self) -> int:  # type: ignore[override]
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:  # type: ignore[override]
        sample = self.samples[idx]

        # Text feature
        text_feature = torch.from_numpy(sample.text_feature.astype(np.float32))
        if self.normalize_text:
            text_feature = torch.nn.functional.normalize(text_feature, dim=-1)

        # Image feature
        image = Image.open(sample.image_path).convert("L")
        image_tensor = self.image_transform(image)

        return {
            "text_feature": text_feature,
            "image": image_tensor,
            "label": torch.tensor(sample.label_id, dtype=torch.long),
            "index": torch.tensor(sample.index, dtype=torch.long),
        }


def load_samples(
    text_features_path: str,
    labels_json_path: str,
    image_json_path: str,
    image_root: Optional[str] = None,
) -> Tuple[List[MultimodalSample], Dict[str, int]]:
    """Load multimodal samples aligning text features with image paths."""

    if not os.path.exists(text_features_path):
        raise FileNotFoundError(f"Text features file not found: {text_features_path}")
    if not os.path.exists(labels_json_path):
        raise FileNotFoundError(f"Labels json file not found: {labels_json_path}")
    if not os.path.exists(image_json_path):
        raise FileNotFoundError(f"Image dataset file not found: {image_json_path}")

    text_features = np.load(text_features_path)
    with open(labels_json_path, "r", encoding="utf-8") as f:
        labels_payload = json.load(f)
    with open(image_json_path, "r", encoding="utf-8") as f:
        image_payload = json.load(f)

    labels: List[str] = labels_payload["labels"]
    indices: List[int] = labels_payload["indices"]

    if len(text_features) != len(labels):
        raise ValueError(
            "The number of text features and labels does not match: "
            f"{len(text_features)} vs {len(labels)}"
        )
    if len(image_payload) != len(text_features):
        raise ValueError(
            "The image dataset size does not match the text features count: "
            f"{len(image_payload)} vs {len(text_features)}"
        )

    # Create label mapping
    unique_labels = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}

    samples: List[MultimodalSample] = []
    for idx, (feature, label_text, record_index) in enumerate(zip(text_features, labels, indices)):
        record = image_payload[record_index]
        images = record.get("images", [])
        if not images:
            raise ValueError(f"Sample at index {record_index} does not contain image paths.")

        image_path = images[0]
        image_path = os.path.expanduser(str(image_path).strip())
        if image_root is not None and not os.path.isabs(image_path):
            image_path = os.path.join(image_root, image_path)
        image_path = os.path.abspath(image_path)

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")

        samples.append(
            MultimodalSample(
                index=record_index,
                text_feature=feature,
                image_path=image_path,
                label_text=label_text,
                label_id=label_to_id[label_text],
            )
        )

    return samples, label_to_id



