"""

This module provides:
- TransformersBackbone: a thin wrapper around Hugging Face ViT.
- AttentionFusionModule: cross-attention-based fusion for multi-layer features.
- AttentionFusionViTBackbone: backbone that extracts CLS tokens from selected ViT layers,
  projects them using a shared linear layer, and fuses them via attention.
- get_attention_fusion_backbone: simple factory function to create the backbone and
  return feature dimensionality.

"""

from typing import List, Tuple

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTForImageClassification

logger = logging.getLogger(__name__)


class TransformersBackbone(nn.Module):
    """
    Wrapper to load a ViT model from Hugging Face Transformers.

    The wrapper returns the model outputs (which include hidden states) when called.
    """

    def __init__(self, backbone_name: str):
        super().__init__()
        # `num_labels=0` and `ignore_mismatched_sizes=True` follow the original pattern.
        # This configuration allows loading pretrained weights even if the classifier head
        # differs from the pretrained checkpoint.
        self.model = ViTForImageClassification.from_pretrained(
            backbone_name,
            num_labels=0,
            ignore_mismatched_sizes=True,
            output_hidden_states=True,
        )

    def forward(self, images: torch.Tensor):
        """
        Forward the input images through the underlying ViT model.

        Returns:
            The Hugging Face model output (e.g., SequenceClassifierOutput) which contains
            `hidden_states` when `output_hidden_states=True`.
        """
        return self.model(images, output_hidden_states=True)


class AttentionFusionModule(nn.Module):
    """
    Cross-attention fusion module that aggregates a list of features into a single vector.

    The module maintains a learnable fusion query and learns per-layer scaling weights.
    """

    def __init__(self, feature_dim: int, num_layers_to_fuse: int, num_heads: int = 8):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_layers_to_fuse = num_layers_to_fuse

        # Fusion query: one query vector per sample (expanded in forward).
        self.fusion_query = nn.Parameter(torch.randn(1, 1, feature_dim))
        nn.init.xavier_normal_(self.fusion_query)

        # MultiheadAttention expects (batch, seq_len, embed_dim) when batch_first=True.
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.1,
        )

        # Small transform after attention (optional; currently apply a LeakyReLU + normalize).
        self.transform = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.1),
        )

        # Per-layer scaling weights (initialized from higher to lower).
        initial_weights = torch.linspace(1.5, 0.5, steps=self.num_layers_to_fuse)
        initial_weights = initial_weights.view(1, self.num_layers_to_fuse, 1)
        self.layer_scaling_weights = nn.Parameter(initial_weights)

    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuse features from multiple layers.

        Args:
            features_list: list of tensors, each with shape (batch, feature_dim).

        Returns:
            fused_feature: tensor with shape (batch, feature_dim).
        """
        if not features_list:
            raise ValueError("features_list must contain at least one feature tensor")

        batch_size = features_list[0].size(0)

        # Stack -> shape (batch, num_layers, feature_dim)
        stacked = torch.stack(features_list, dim=1)

        # Apply per-layer scaling
        weighted = stacked * self.layer_scaling_weights

        # Expand query to batch size -> (batch, 1, feature_dim)
        query = self.fusion_query.expand(batch_size, -1, -1)

        # Cross-attention: query attends to the weighted layer features
        fused, _ = self.attention(query=query, key=weighted, value=weighted)

        fused = fused.squeeze(1)  # -> (batch, feature_dim)

        # Non-linearity + normalization
        fused = F.leaky_relu(fused, negative_slope=0.1)
        fused = F.normalize(fused, p=2, dim=1)

        return fused


class AttentionFusionViTBackbone(nn.Module):
    """
    ViT backbone that extracts CLS tokens from specified ViT layers, projects them using
    a shared linear layer, and fuses them using AttentionFusionModule.

    The shared projection reduces parameter duplication and enforces a common embedding space.
    """

    def __init__(self, backbone_name: str, layers_to_use: List[int]):
        super().__init__()
        self.backbone = TransformersBackbone(backbone_name)

        # Infer feature dimension from backbone name heuristically (preserve original behavior)
        if "large" in backbone_name.lower():
            self.feature_dim = 1024
        else:
            self.feature_dim = 768

        self.layers_to_use = list(layers_to_use)

        # Shared projection layer for all selected CLS tokens
        self.shared_projection = nn.Linear(self.feature_dim, self.feature_dim)

        self.fusion_module = AttentionFusionModule(
            feature_dim=self.feature_dim,
            num_layers_to_fuse=len(self.layers_to_use),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: run backbone, extract CLS tokens from selected layers,
        apply shared projection and fuse.

        Returns:
            fused_features: tensor with shape (batch, feature_dim)
        """
        outputs = self.backbone(x)
        hidden_states = outputs.hidden_states  # tuple of layer outputs

        projected_features = []
        for layer_idx in self.layers_to_use:
            # hidden_states include embedding outputs; the classifier output is usually last,
            # so access by index safely.
            # The original code used `hidden_states[layer_idx + 1]`, but here we attempt to
            # access the corresponding hidden state. To be consistent, we try the index directly
            # and fall back gracefully if out-of-range.
            hs_index = layer_idx + 1 if layer_idx + 1 < len(hidden_states) else None
            if hs_index is None:
                logger.warning("Layer index %s is out of range (hidden_states length=%d)",
                               layer_idx, len(hidden_states))
                continue

            # Extract CLS token (first token)
            raw_cls = hidden_states[hs_index][:, 0]  # (batch, feature_dim)
            projected = self.shared_projection(raw_cls)
            projected = F.leaky_relu(projected, negative_slope=0.1)
            projected = F.normalize(projected, p=2, dim=1)
            projected_features.append(projected)

        # If no valid projected features, return the last layer CLS token as fallback
        if not projected_features:
            last_hs = hidden_states[-1][:, 0]
            fallback = F.normalize(last_hs, p=2, dim=1)
            return fallback

        fused = self.fusion_module(projected_features)
        return fused


def get_attention_fusion_backbone(backbone_name: str, layers_to_use: List[int]) -> Tuple[nn.Module, int]:
    """
    Factory function that creates an AttentionFusionViTBackbone and returns (model, feature_dim).
    """
    model = AttentionFusionViTBackbone(backbone_name=backbone_name, layers_to_use=layers_to_use)
    return model, model.feature_dim


if __name__ == "__main__":
    # Simple demonstration / smoke test
    logging.basicConfig(level=logging.INFO)
    logger.info("Starting attention-fusion ViT demo")

    BACKBONE = "google/vit-base-patch16-224-in21k"
    LAYERS = [2, 6, 10]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, feat_dim = get_attention_fusion_backbone(BACKBONE, LAYERS)
    model.to(device)

    batch_size = 4
    img_size = 224
    dummy = torch.randn(batch_size, 3, img_size, img_size).to(device)

    model.eval()
    with torch.no_grad():
        out = model(dummy)

    logger.info("Input shape: %s", tuple(dummy.shape))
    logger.info("Output shape: %s", tuple(out.shape))
    assert out.shape == (batch_size, feat_dim), "Output feature shape mismatch"

    logger.info("Demo finished successfully")
