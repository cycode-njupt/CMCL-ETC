from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter


def accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    predicted = preds.argmax(dim=-1)
    correct = (predicted == labels).sum().item()
    return correct / labels.numel()


def set_seed(seed: int) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 4,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )


@dataclass
class TrainState:
    global_step: int = 0
    best_val_acc: float = 0.0


def run_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    state: TrainState,
    epoch: int,
    gradient_clip: Optional[float] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
    writer: Optional[SummaryWriter] = None,
    train: bool = True,
    prefix: str = "train",
) -> dict[str, float]:
    model.train(train)
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    nan_count = 0
    max_nan_batches = 10  # Maximum consecutive NaN batches before stopping

    for step, batch in enumerate(dataloader):
        labels = batch["label"].to(device)
        inputs = {k: v.to(device) for k, v in batch.items() if k != "label"}
        batch_size = labels.size(0)

        torch.set_grad_enabled(train)

        if scaler is not None and train:
            with torch.amp.autocast('cuda'):
                outputs = model({**inputs, "label": labels})
            loss = outputs["loss"]
            
            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                print(f"Warning: NaN/Inf loss detected at step {step} (epoch {epoch}), skipping this batch (NaN count: {nan_count})")
                if nan_count >= max_nan_batches:
                    print(f"ERROR: Too many NaN batches ({nan_count}), stopping training to prevent model corruption")
                    raise RuntimeError(f"Training stopped due to {nan_count} consecutive NaN batches")
                optimizer.zero_grad(set_to_none=True)
                continue
            nan_count = 0  # Reset counter on successful batch
            
            scaler.scale(loss).backward()
            if gradient_clip is not None:
                scaler.unscale_(optimizer)
                # Check for NaN gradients before clipping
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    nan_count += 1
                    print(f"Warning: NaN/Inf gradient norm detected at step {step} (epoch {epoch}), skipping this batch (NaN count: {nan_count})")
                    if nan_count >= max_nan_batches:
                        print(f"ERROR: Too many NaN gradient batches ({nan_count}), stopping training")
                        raise RuntimeError(f"Training stopped due to {nan_count} consecutive NaN gradient batches")
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    continue
                nan_count = 0  # Reset counter on successful batch
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        else:
            outputs = model({**inputs, "label": labels})
            loss = outputs["loss"]
            
            # Check for NaN loss
            if torch.isnan(loss) or torch.isinf(loss):
                nan_count += 1
                print(f"Warning: NaN/Inf loss detected at step {step} (epoch {epoch}), skipping this batch (NaN count: {nan_count})")
                if nan_count >= max_nan_batches:
                    print(f"ERROR: Too many NaN batches ({nan_count}), stopping training to prevent model corruption")
                    raise RuntimeError(f"Training stopped due to {nan_count} consecutive NaN batches")
                if train:
                    optimizer.zero_grad(set_to_none=True)
                continue
            nan_count = 0  # Reset counter on successful batch
            
            if train:
                loss.backward()
                if gradient_clip is not None:
                    # Check for NaN gradients before clipping
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                    if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                        nan_count += 1
                        print(f"Warning: NaN/Inf gradient norm detected at step {step} (epoch {epoch}), skipping this batch (NaN count: {nan_count})")
                        if nan_count >= max_nan_batches:
                            print(f"ERROR: Too many NaN gradient batches ({nan_count}), stopping training")
                            raise RuntimeError(f"Training stopped due to {nan_count} consecutive NaN gradient batches")
                        optimizer.zero_grad(set_to_none=True)
                        continue
                    nan_count = 0  # Reset counter on successful batch
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        logits = outputs["logits"].detach()
        loss_value = loss.item()
        if not (math.isnan(loss_value) or math.isinf(loss_value)):
            running_loss += loss_value * batch_size
            running_acc += accuracy(logits, labels) * batch_size
            total_samples += batch_size

        if train:
            state.global_step += 1
            if writer is not None:
                writer.add_scalar(f"{prefix}/loss", loss.item(), state.global_step)

    epoch_loss = running_loss / max(total_samples, 1)
    epoch_acc = running_acc / max(total_samples, 1)

    if writer is not None:
        writer.add_scalar(f"{prefix}/epoch_loss", epoch_loss, epoch)
        writer.add_scalar(f"{prefix}/epoch_acc", epoch_acc, epoch)

    return {"loss": epoch_loss, "accuracy": epoch_acc}


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    total_samples = 0
    
    # 收集所有预测和标签用于计算f1、recall、precision
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            labels = batch["label"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "label"}
            outputs = model({**inputs, "label": labels})
            loss = outputs["loss"]
            logits = outputs["logits"]

            batch_size = labels.size(0)
            loss_value = loss.item()
            # Skip NaN/Inf losses in evaluation
            if not (math.isnan(loss_value) or math.isinf(loss_value)):
                running_loss += loss_value * batch_size
                running_acc += accuracy(logits, labels) * batch_size
                total_samples += batch_size
                
                # 收集预测和标签
                preds = logits.argmax(dim=-1).cpu().numpy()
                labels_np = labels.cpu().numpy()
                all_preds.extend(preds.tolist())
                all_labels.extend(labels_np.tolist())

    # 计算f1、recall、precision
    f1_score = 0.0
    recall = 0.0
    precision = 0.0
    
    if len(all_preds) > 0:
        preds_tensor = torch.tensor(all_preds)
        labels_tensor = torch.tensor(all_labels)
        
        # 计算类别数量
        num_classes = max(int(labels_tensor.max().item()) + 1, int(preds_tensor.max().item()) + 1)
        
        # 构建混淆矩阵
        confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
        for true_label, pred_label in zip(labels_tensor, preds_tensor):
            confusion[int(true_label), int(pred_label)] += 1
        
        # 计算每个类别的precision、recall、f1
        true_positive = confusion.diag().float()
        predicted_positive = confusion.sum(dim=0).float().clamp(min=1)
        actual_positive = confusion.sum(dim=1).float().clamp(min=1)
        
        precision_per_class = true_positive / predicted_positive
        recall_per_class = true_positive / actual_positive
        f1_per_class = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class).clamp(min=1e-12)
        
        # 计算宏平均（macro average）
        precision = precision_per_class.mean().item()
        recall = recall_per_class.mean().item()
        f1_score = f1_per_class.mean().item()

    return {
        "loss": running_loss / max(total_samples, 1),
        "accuracy": running_acc / max(total_samples, 1),
        "f1": f1_score,
        "recall": recall,
        "precision": precision,
    }