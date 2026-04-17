from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_mlp(input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, output_dim),
    )


class CoordinateAttention(nn.Module):
    """Coordinate attention module that preserves long-range dependencies along H/W axes."""

    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        mip = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mip, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(mip, channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        identity = x
        b, c, h, w = x.size()
        x_h = x.mean(dim=3, keepdim=True)  # (B, C, H, 1)
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # (B, C, W, 1)
        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_h * a_w


class CrossAttentionBlock(nn.Module):
    """A single cross-attention block with residual connections and layer norm."""
    
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=False,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        
    def forward(
        self, 
        query: torch.Tensor,  # (1, B, H) or (B, H)
        key_value: torch.Tensor,  # (1, B, H) or (B, H)
        is_text: bool = True  # True for text, False for image (not used but kept for compatibility)
    ) -> torch.Tensor:
        # Ensure sequence dimension
        if query.dim() == 2:
            query = query.unsqueeze(0)  # (B, H) -> (1, B, H)
        if key_value.dim() == 2:
            key_value = key_value.unsqueeze(0)  # (B, H) -> (1, B, H)
        
        # Cross-attention: query attends to key_value
        # Pre-norm architecture
        query_norm = self.norm1(query)
        key_value_norm = self.norm2(key_value)
        attn_output, _ = self.cross_attn(query_norm, key_value_norm, key_value_norm)
        query = query + attn_output  # Residual connection
        
        # FFN with pre-norm
        query_norm = self.norm2(query)
        query_flat = query_norm.squeeze(0)  # (1, B, H) -> (B, H)
        ffn_output = self.ffn(query_flat)
        query_flat = query_flat + ffn_output  # Residual connection
        query = query_flat.unsqueeze(0)  # (B, H) -> (1, B, H)
        
        return query


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, downsample: bool = False) -> None:
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.GELU()
        self.coord_attn = CoordinateAttention(out_channels)
        if downsample or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.coord_attn(out)
        out = self.act(out + residual)
        return out


class EnhancedLightCNN(nn.Module):
    """Stronger CNN tailored for 40x40 grayscale traffic images."""

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage1 = ConvBlock(64, 128, downsample=True)
        self.stage2 = ConvBlock(128, 192, downsample=True)
        self.stage3 = ConvBlock(192, 256, downsample=True)
        self.stage4 = ConvBlock(256, 256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(256, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.proj(x)


@dataclass
class FusionConfig:
    text_input_dim: int
    hidden_dim: int = 512
    num_heads: int = 4
    dropout: float = 0.1
    contrastive_temperature: float = 0.07
    lambda_contrastive: float = 0.1
    lambda_align: float = 0.0
    num_classes: int = 10
    label_smoothing: float = 0.0
    class_weights: Optional[list[float]] = None
    num_fusion_layers: int = 1  # Number of cross-attention fusion layers
    use_adaptive_gating: bool = True  # Whether to use adaptive gating network
    use_fixed_weights: bool = False  # Whether to use fixed weight fusion
    fixed_alpha: float = 0.5  # Fixed weight for text modality
    fixed_beta: float = 0.5  # Fixed weight for image modality


class AdaptiveContrastiveFusionModel(nn.Module):
    """Multimodal fusion network with adaptive gating and contrastive learning."""

    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config

        self.text_in = nn.Linear(config.text_input_dim, config.hidden_dim)
        self.text_proj = nn.Sequential(
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.text_norm = nn.LayerNorm(config.hidden_dim)

        self.image_encoder = EnhancedLightCNN(output_dim=config.hidden_dim)
        self.image_norm = nn.LayerNorm(config.hidden_dim)

        # Multi-layer cross-attention blocks
        self.num_fusion_layers = config.num_fusion_layers
        self.text_blocks = nn.ModuleList([
            CrossAttentionBlock(config.hidden_dim, config.num_heads, config.dropout)
            for _ in range(config.num_fusion_layers)
        ])
        self.image_blocks = nn.ModuleList([
            CrossAttentionBlock(config.hidden_dim, config.num_heads, config.dropout)
            for _ in range(config.num_fusion_layers)
        ])

        self.gating_network = _build_mlp(
            input_dim=config.hidden_dim * 2,
            hidden_dim=config.hidden_dim,
            output_dim=2,
            dropout=config.dropout,
        )
        
        # Additional fusion strategy: concat + MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.Dropout(config.dropout),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim // 2, config.num_classes),
        )

        # Ensure temperature is not too small to prevent numerical instability
        self.temperature = max(config.contrastive_temperature, 0.01)
        self.lambda_contrastive = config.lambda_contrastive
        self.lambda_align = config.lambda_align
        self.label_smoothing = config.label_smoothing
        if config.class_weights is not None:
            weights = torch.tensor(config.class_weights, dtype=torch.float32)
            self.register_buffer("class_weights", weights)
        else:
            self.class_weights = None

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        text = batch["text_feature"]  # (B, D_t)
        image = batch["image"]        # (B, 1, H, W)
        
        # Check for NaN/Inf in inputs
        if torch.isnan(text).any() or torch.isinf(text).any():
            raise ValueError("NaN/Inf detected in text features")
        if torch.isnan(image).any() or torch.isinf(image).any():
            raise ValueError("NaN/Inf detected in image features")

        text_hidden = self.text_in(text)
        text_emb = self.text_proj(text_hidden) + text_hidden
        text_emb = self.text_norm(text_emb)
        
        # Check intermediate outputs
        if torch.isnan(text_emb).any() or torch.isinf(text_emb).any():
            raise ValueError("NaN/Inf detected in text_emb after projection")

        image_emb = self.image_norm(self.image_encoder(image))  # (B, H)
        
        # Check intermediate outputs
        if torch.isnan(image_emb).any() or torch.isinf(image_emb).any():
            raise ValueError("NaN/Inf detected in image_emb after encoding")

        text_seq = text_emb.unsqueeze(0)  # (1, B, H)
        image_seq = image_emb.unsqueeze(0)

        # Multi-layer cross-attention
        text_enhanced = text_seq
        image_enhanced = image_seq
        for i in range(self.num_fusion_layers):
            text_enhanced = self.text_blocks[i](text_enhanced, image_enhanced, is_text=True)
            image_enhanced = self.image_blocks[i](image_enhanced, text_enhanced, is_text=False)

        text_enhanced = text_enhanced.squeeze(0)  # (1, B, H) -> (B, H)
        image_enhanced = image_enhanced.squeeze(0)  # (1, B, H) -> (B, H)

        # Dual fusion strategy: gating + concat-MLP
        gating_input = torch.cat([text_enhanced, image_enhanced], dim=-1)
        
        # Adaptive gating or fixed weights
        if self.config.use_adaptive_gating:
            gating_logits = self.gating_network(gating_input)
            fusion_weights = F.softmax(gating_logits, dim=-1)
            alpha = fusion_weights[:, 0:1]
            beta = fusion_weights[:, 1:2]
            fused_gating = alpha * text_enhanced + beta * image_enhanced
        elif self.config.use_fixed_weights:
            # Fixed weight fusion
            alpha = torch.tensor(self.config.fixed_alpha, device=text_enhanced.device, dtype=text_enhanced.dtype)
            beta = torch.tensor(self.config.fixed_beta, device=text_enhanced.device, dtype=text_enhanced.dtype)
            fused_gating = alpha * text_enhanced + beta * image_enhanced
        else:
            # Concat-only: no gating, will only use fused_concat
            fused_gating = torch.zeros_like(text_enhanced)
        
        # Concat-MLP fusion
        fused_concat = self.fusion_mlp(gating_input)
        
        # Combine both fusion strategies (weighted average) or use concat-only
        if self.config.use_adaptive_gating or self.config.use_fixed_weights:
            fused = 0.6 * fused_gating + 0.4 * fused_concat
        else:
            # Concat-only fusion
            fused = fused_concat
        logits = self.classifier(fused)

        losses: dict[str, torch.Tensor] = {}
        if "label" in batch:
            weight = None
            if self.class_weights is not None:
                weight = self.class_weights.to(logits.device)
            losses["classification"] = F.cross_entropy(
                logits,
                batch["label"],
                weight=weight,
                label_smoothing=self.label_smoothing,
            )

        text_norm = F.normalize(text_emb, dim=-1)
        image_norm = F.normalize(image_emb, dim=-1)

        if self.lambda_contrastive > 0:
            contrastive_loss = self._contrastive_loss(text_norm, image_norm)
            # Check for NaN in contrastive loss
            if torch.isnan(contrastive_loss) or torch.isinf(contrastive_loss):
                # If contrastive loss is NaN, set it to 0 to prevent training collapse
                contrastive_loss = torch.tensor(0.0, device=contrastive_loss.device, dtype=contrastive_loss.dtype)
            losses["contrastive"] = self.lambda_contrastive * contrastive_loss

        if self.lambda_align > 0:
            align_loss = F.mse_loss(text_norm, image_norm)
            # Check for NaN in alignment loss
            if torch.isnan(align_loss) or torch.isinf(align_loss):
                align_loss = torch.tensor(0.0, device=align_loss.device, dtype=align_loss.dtype)
            losses["alignment"] = self.lambda_align * align_loss

        total_loss = None
        if losses:
            # Check each loss component before summing
            valid_losses = []
            for name, loss_val in losses.items():
                if torch.isnan(loss_val) or torch.isinf(loss_val):
                    print(f"Warning: NaN/Inf detected in {name} loss, setting to 0")
                    valid_losses.append(torch.tensor(0.0, device=loss_val.device, dtype=loss_val.dtype))
                else:
                    valid_losses.append(loss_val)
            total_loss = torch.stack(valid_losses).sum()
            
            # Final check on total loss
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                # If total loss is still NaN, return a small positive value to prevent complete collapse
                total_loss = torch.tensor(1e-6, device=total_loss.device, dtype=total_loss.dtype)
        return {
            "logits": logits,
            "fused": fused,
            "text_emb": text_norm,
            "image_emb": image_norm,
            "loss": total_loss,
            "loss_components": losses,
        }

    def _contrastive_loss(self, text_feat: torch.Tensor, image_feat: torch.Tensor) -> torch.Tensor:
        logits = text_feat @ image_feat.t() / self.temperature
        # Clamp logits to prevent numerical overflow (especially with small temperature)
        logits = torch.clamp(logits, min=-50.0, max=50.0)
        labels = torch.arange(text_feat.size(0), device=text_feat.device)
        loss_text = F.cross_entropy(logits, labels)
        loss_image = F.cross_entropy(logits.t(), labels)
        return (loss_text + loss_image) / 2

    def predict(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            outputs = self.forward(batch)
            return torch.softmax(outputs["logits"], dim=-1)