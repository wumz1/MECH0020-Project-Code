#!/usr/bin/env python3
"""
Train and evaluate spin-axis/RPM models from structured marker-trajectory data.

The final report model is the CNN+MLP fusion branch. Other architectures remain
in this file for comparison experiments. Each model predicts a normalised
spin-axis vector and a scalar RPM value from an 11-frame sequence of 3D marker
coordinates.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spin_case_tables_loader import create_split_loaders


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_activation(name: str) -> nn.Module:
    """Create an activation layer from a command-line string."""
    key = str(name).lower()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name}")


def _kabsch_rotation_torch(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Differentiable Kabsch alignment used by the physics-hybrid model."""
    src_centered = src - src.mean(dim=-2, keepdim=True)
    dst_centered = dst - dst.mean(dim=-2, keepdim=True)
    covariance = src_centered.transpose(-2, -1) @ dst_centered
    u, _, vh = torch.linalg.svd(covariance)
    rotation = vh.transpose(-2, -1) @ u.transpose(-2, -1)
    det = torch.det(rotation)
    if torch.any(det < 0):
        vh_fixed = vh.clone()
        neg_mask = det < 0
        vh_fixed[neg_mask, -1, :] *= -1.0
        rotation = vh_fixed.transpose(-2, -1) @ u.transpose(-2, -1)
    return rotation


def _rotmat_to_rotvec_torch(rotation: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle rotation vectors in PyTorch."""
    trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
    cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta)

    axis_raw = torch.stack(
        [
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ],
        dim=-1,
    )
    denom = (2.0 * sin_theta).unsqueeze(-1)
    safe_axis = axis_raw / torch.where(denom.abs() < 1.0e-8, torch.ones_like(denom), denom)
    safe_axis = F.normalize(safe_axis, dim=-1, eps=1.0e-8)
    rotvec = safe_axis * theta.unsqueeze(-1)

    small_mask = theta < 1.0e-8
    if torch.any(small_mask):
        rotvec = torch.where(small_mask.unsqueeze(-1), torch.zeros_like(rotvec), rotvec)
    return rotvec


def compute_physics_omega_sequence(inputs_t39: torch.Tensor, time_s: torch.Tensor | None = None) -> torch.Tensor:
    """Estimate a per-step angular-velocity sequence from 3D marker coordinates."""
    points = inputs_t39.reshape(inputs_t39.shape[0], inputs_t39.shape[1], -1, 3)
    src = points[:, :-1, :, :].reshape(-1, points.shape[2], 3)
    dst = points[:, 1:, :, :].reshape(-1, points.shape[2], 3)
    rotation = _kabsch_rotation_torch(src, dst)
    rotvec = _rotmat_to_rotvec_torch(rotation).reshape(inputs_t39.shape[0], inputs_t39.shape[1] - 1, 3)
    rpm_scale = 60.0 / (2.0 * math.pi)
    if time_s is None:
        dt = torch.full(
            (inputs_t39.shape[0], inputs_t39.shape[1] - 1, 1),
            1.0 / max(inputs_t39.shape[1] - 1, 1),
            dtype=inputs_t39.dtype,
            device=inputs_t39.device,
        )
    else:
        dt = (time_s[:, 1:] - time_s[:, :-1]).clamp_min(1.0e-8).unsqueeze(-1)
    return rotvec / dt * rpm_scale


class EGNNSimpleLayer(nn.Module):
    """Single message-passing layer for the experimental EGNN model."""

    def __init__(self, hidden_dim: int, *, activation: str = "silu", dropout: float = 0.0) -> None:
        super().__init__()
        edge_layers: List[nn.Module] = [
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            make_activation(activation),
        ]
        if dropout > 0.0:
            edge_layers.append(nn.Dropout(dropout))
        edge_layers.extend(
            [
                nn.Linear(hidden_dim, hidden_dim),
                make_activation(activation),
            ]
        )
        self.edge_mlp = nn.Sequential(*edge_layers)
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            make_activation(activation),
            nn.Linear(hidden_dim, 1),
        )
        node_layers: List[nn.Module] = [
            nn.Linear(hidden_dim * 2, hidden_dim),
            make_activation(activation),
        ]
        if dropout > 0.0:
            node_layers.append(nn.Dropout(dropout))
        node_layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.node_mlp = nn.Sequential(*node_layers)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update node features and coordinates using pairwise messages."""
        num_nodes = h.shape[1]
        diff = x.unsqueeze(2) - x.unsqueeze(1)
        radial = (diff**2).sum(dim=-1, keepdim=True)
        h_i = h.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        h_j = h.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        edge_messages = self.edge_mlp(torch.cat([h_i, h_j, radial], dim=-1))

        mask = (~torch.eye(num_nodes, device=h.device, dtype=torch.bool)).view(1, num_nodes, num_nodes, 1)
        edge_messages = edge_messages * mask
        coord_weights = self.coord_mlp(edge_messages) * mask

        delta_x = (diff * coord_weights).sum(dim=2) / max(num_nodes - 1, 1)
        updated_x = x + delta_x

        aggregated_messages = edge_messages.sum(dim=2) / max(num_nodes - 1, 1)
        updated_h = h + self.node_mlp(torch.cat([h, aggregated_messages], dim=-1))
        return updated_h, updated_x


class TemporalEGNNSpinRegressor(nn.Module):
    """Experimental equivariant graph model over marker nodes and time."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.05,
        activation: str = "silu",
        temporal_hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        if in_channels % 3 != 0:
            raise ValueError(f"EGNN requires 3D point channels, got in_channels={in_channels}.")

        self.num_points = in_channels // 3
        self.hidden_dim = int(hidden_dim)
        self.node_embedding = nn.Embedding(self.num_points, self.hidden_dim)
        self.coord_proj = nn.Linear(3, self.hidden_dim)
        self.delta_proj = nn.Linear(3, self.hidden_dim)
        self.layers = nn.ModuleList(
            [
                EGNNSimpleLayer(
                    self.hidden_dim,
                    activation=activation,
                    dropout=dropout,
                )
                for _ in range(int(num_layers))
            ]
        )

        frame_dim = self.num_points * (self.hidden_dim + 3)
        frame_layers: List[nn.Module] = [nn.Linear(frame_dim, 256), make_activation(activation)]
        if dropout > 0.0:
            frame_layers.append(nn.Dropout(dropout))
        frame_layers.extend([nn.Linear(256, 256), make_activation(activation)])
        self.frame_projection = nn.Sequential(*frame_layers)

        temporal_stem_layers: List[nn.Module] = [
            nn.Conv1d(256, temporal_hidden_dim, kernel_size=5, padding=2),
            make_activation(activation),
        ]
        self.temporal_stem = nn.Sequential(*temporal_stem_layers)
        self.temporal_blocks = nn.Sequential(
            ResidualDilatedBlock(temporal_hidden_dim, dilation=1, dropout=dropout, activation=activation, use_batchnorm=False),
            ResidualDilatedBlock(temporal_hidden_dim, dilation=2, dropout=dropout, activation=activation, use_batchnorm=False),
            ResidualDilatedBlock(temporal_hidden_dim, dilation=4, dropout=dropout, activation=activation, use_batchnorm=False),
            ResidualDilatedBlock(temporal_hidden_dim, dilation=8, dropout=dropout, activation=activation, use_batchnorm=False),
            ResidualDilatedBlock(temporal_hidden_dim, dilation=16, dropout=dropout, activation=activation, use_batchnorm=False),
        )
        self.temporal_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.temporal_max_pool = nn.AdaptiveMaxPool1d(1)

        head_layers: List[nn.Module] = [
            nn.Linear(temporal_hidden_dim * 2, 256),
            make_activation(activation),
        ]
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        head_layers.extend([nn.Linear(256, 128), make_activation(activation)])
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        self.head = nn.Sequential(*head_layers)
        self.axis_head = nn.Linear(128, 3)
        self.rpm_head = nn.Linear(128, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run graph message passing per frame and temporal pooling across frames."""
        coords = raw_inputs_11x39 if raw_inputs_11x39 is not None else inputs_11x39
        batch_size, time_steps, feature_dim = coords.shape
        points = coords.reshape(batch_size, time_steps, self.num_points, 3)

        deltas = torch.zeros_like(points)
        deltas[:, 1:, :, :] = points[:, 1:, :, :] - points[:, :-1, :, :]

        node_ids = torch.arange(self.num_points, device=points.device)
        node_embed = self.node_embedding(node_ids).view(1, 1, self.num_points, self.hidden_dim)
        h = node_embed + self.coord_proj(points) + self.delta_proj(deltas)
        x = points

        h = h.reshape(batch_size * time_steps, self.num_points, self.hidden_dim)
        x = x.reshape(batch_size * time_steps, self.num_points, 3)
        for layer in self.layers:
            h, x = layer(h, x)

        frame_features = torch.cat([h, x], dim=-1).reshape(batch_size * time_steps, -1)
        frame_features = self.frame_projection(frame_features).reshape(batch_size, time_steps, -1)

        temporal_features = self.temporal_stem(frame_features.transpose(1, 2))
        temporal_features = self.temporal_blocks(temporal_features)
        pooled = torch.cat(
            [self.temporal_avg_pool(temporal_features), self.temporal_max_pool(temporal_features)],
            dim=1,
        ).flatten(1)
        features = self.head(pooled)
        axis = F.normalize(self.axis_head(features), dim=-1, eps=1.0e-8)
        rpm = self.rpm_head(features)
        return torch.cat([axis, rpm], dim=-1)


class MLPSpinRegressor(nn.Module):
    """Baseline fully connected model using flattened marker trajectories."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...] = (512, 256, 128),
        dropout: float = 0.2,
        activation: str = "relu",
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.backbone = nn.Sequential(*layers)
        self.axis_head = nn.Linear(in_dim, 3)
        self.rpm_head = nn.Linear(in_dim, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict unit spin axis and RPM from flattened features."""
        features = inputs_11x39.reshape(inputs_11x39.shape[0], -1)
        features = self.backbone(features)
        axis = F.normalize(self.axis_head(features), dim=-1)
        rpm = self.rpm_head(features)
        return torch.cat([axis, rpm], dim=-1)


class CNN1DSpinRegressor(nn.Module):
    """Temporal 1D-CNN baseline over marker-coordinate channels."""

    def __init__(
        self,
        in_channels: int,
        dropout: float = 0.2,
        activation: str = "relu",
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        feature_layers: List[nn.Module] = []
        conv_dims = [(in_channels, 64), (64, 128), (128, 128), (128, 256)]
        for layer_index, (in_dim, out_dim) in enumerate(conv_dims):
            feature_layers.append(nn.Conv1d(in_dim, out_dim, kernel_size=3, padding=1))
            if use_batchnorm:
                feature_layers.append(nn.BatchNorm1d(out_dim))
            feature_layers.append(make_activation(activation))
            if layer_index == 1:
                feature_layers.append(nn.MaxPool1d(kernel_size=2, stride=2))
        feature_layers.append(nn.AdaptiveAvgPool1d(1))
        self.features = nn.Sequential(*feature_layers)

        head_layers: List[nn.Module] = [nn.Flatten(), nn.Linear(256, 256)]
        if use_batchnorm:
            head_layers.append(nn.BatchNorm1d(256))
        head_layers.append(make_activation(activation))
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        head_layers.append(nn.Linear(256, 128))
        if use_batchnorm:
            head_layers.append(nn.BatchNorm1d(128))
        head_layers.append(make_activation(activation))
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        self.head = nn.Sequential(*head_layers)
        self.axis_head = nn.Linear(128, 3)
        self.rpm_head = nn.Linear(128, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply temporal convolutions and output axis/RPM predictions."""
        features = inputs_11x39.transpose(1, 2)
        features = self.features(features)
        features = self.head(features)
        axis = F.normalize(self.axis_head(features), dim=-1)
        rpm = self.rpm_head(features)
        return torch.cat([axis, rpm], dim=-1)


class ResidualDilatedBlock(nn.Module):
    """Residual 1D convolution block with optional dilation and dropout."""

    def __init__(
        self,
        channels: int,
        *,
        dilation: int,
        dropout: float,
        activation: str,
        use_batchnorm: bool,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
        ]
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(channels))
        layers.append(make_activation(activation))
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Conv1d(channels, channels, kernel_size=3, padding=1))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(channels))
        self.block = nn.Sequential(*layers)
        self.out_activation = make_activation(activation)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the residual block and activation."""
        outputs = self.block(inputs)
        return self.out_activation(outputs + inputs)


class ResidualDilatedCNN1DSpinRegressor(nn.Module):
    """Dilated temporal CNN that sees longer time spans without large kernels."""

    def __init__(
        self,
        in_channels: int,
        dropout: float = 0.1,
        activation: str = "silu",
        use_batchnorm: bool = False,
        hidden_channels: int = 128,
    ) -> None:
        super().__init__()
        stem_layers: List[nn.Module] = [nn.Conv1d(in_channels, hidden_channels, kernel_size=3, padding=1)]
        if use_batchnorm:
            stem_layers.append(nn.BatchNorm1d(hidden_channels))
        stem_layers.append(make_activation(activation))
        self.stem = nn.Sequential(*stem_layers)

        dilations = (1, 2, 4, 8, 16, 1)
        self.blocks = nn.Sequential(
            *[
                ResidualDilatedBlock(
                    hidden_channels,
                    dilation=dilation,
                    dropout=dropout,
                    activation=activation,
                    use_batchnorm=use_batchnorm,
                )
                for dilation in dilations
            ]
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        head_input_dim = hidden_channels * 2
        head_layers: List[nn.Module] = [nn.Linear(head_input_dim, 256)]
        if use_batchnorm:
            head_layers.append(nn.BatchNorm1d(256))
        head_layers.append(make_activation(activation))
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        head_layers.append(nn.Linear(256, 128))
        if use_batchnorm:
            head_layers.append(nn.BatchNorm1d(128))
        head_layers.append(make_activation(activation))
        if dropout > 0.0:
            head_layers.append(nn.Dropout(dropout))
        self.head = nn.Sequential(*head_layers)
        self.axis_head = nn.Linear(128, 3)
        self.rpm_head = nn.Linear(128, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict spin parameters from temporal convolutional features."""
        features = inputs_11x39.transpose(1, 2)
        features = self.stem(features)
        features = self.blocks(features)
        pooled = torch.cat([self.avg_pool(features), self.max_pool(features)], dim=1).flatten(1)
        features = self.head(pooled)
        axis = F.normalize(self.axis_head(features), dim=-1)
        rpm = self.rpm_head(features)
        return torch.cat([axis, rpm], dim=-1)


class CNNMLPFusionSpinRegressor(nn.Module):
    """Final fusion model combining global, temporal, and difference features."""

    def __init__(
        self,
        input_dim: int,
        in_channels: int,
        dropout: float = 0.1,
        activation: str = "silu",
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        diff_input_dim = input_dim - in_channels
        mlp_layers: List[nn.Module] = [
            nn.Linear(input_dim + diff_input_dim, 1024),
        ]
        if use_batchnorm:
            mlp_layers.append(nn.BatchNorm1d(1024))
        mlp_layers.append(make_activation(activation))
        if dropout > 0.0:
            mlp_layers.append(nn.Dropout(dropout))
        mlp_layers.append(nn.Linear(1024, 512))
        if use_batchnorm:
            mlp_layers.append(nn.BatchNorm1d(512))
        mlp_layers.append(make_activation(activation))
        if dropout > 0.0:
            mlp_layers.append(nn.Dropout(dropout))
        mlp_layers.append(nn.Linear(512, 256))
        if use_batchnorm:
            mlp_layers.append(nn.BatchNorm1d(256))
        mlp_layers.append(make_activation(activation))
        self.mlp_branch = nn.Sequential(*mlp_layers)

        stem_layers: List[nn.Module] = [nn.Conv1d(in_channels, 128, kernel_size=3, padding=1)]
        if use_batchnorm:
            stem_layers.append(nn.BatchNorm1d(128))
        stem_layers.append(make_activation(activation))
        self.temporal_stem = nn.Sequential(*stem_layers)
        self.temporal_blocks = nn.Sequential(
            ResidualDilatedBlock(128, dilation=1, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=2, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=4, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=8, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=16, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
        )
        self.temporal_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.temporal_max_pool = nn.AdaptiveMaxPool1d(1)
        temporal_head_layers: List[nn.Module] = [nn.Linear(256, 256)]
        if use_batchnorm:
            temporal_head_layers.append(nn.BatchNorm1d(256))
        temporal_head_layers.append(make_activation(activation))
        if dropout > 0.0:
            temporal_head_layers.append(nn.Dropout(dropout))
        self.temporal_head = nn.Sequential(*temporal_head_layers)

        diff_stem_layers: List[nn.Module] = [nn.Conv1d(in_channels, 128, kernel_size=5, padding=2)]
        if use_batchnorm:
            diff_stem_layers.append(nn.BatchNorm1d(128))
        diff_stem_layers.append(make_activation(activation))
        self.diff_stem = nn.Sequential(*diff_stem_layers)
        self.diff_blocks = nn.Sequential(
            ResidualDilatedBlock(128, dilation=1, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=2, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=4, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
            ResidualDilatedBlock(128, dilation=8, dropout=dropout, activation=activation, use_batchnorm=use_batchnorm),
        )
        self.diff_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.diff_max_pool = nn.AdaptiveMaxPool1d(1)
        diff_head_layers: List[nn.Module] = [nn.Linear(256, 256)]
        if use_batchnorm:
            diff_head_layers.append(nn.BatchNorm1d(256))
        diff_head_layers.append(make_activation(activation))
        if dropout > 0.0:
            diff_head_layers.append(nn.Dropout(dropout))
        self.diff_head = nn.Sequential(*diff_head_layers)

        fusion_layers: List[nn.Module] = [nn.Linear(768, 256)]
        if use_batchnorm:
            fusion_layers.append(nn.BatchNorm1d(256))
        fusion_layers.append(make_activation(activation))
        if dropout > 0.0:
            fusion_layers.append(nn.Dropout(dropout))
        fusion_layers.append(nn.Linear(256, 128))
        if use_batchnorm:
            fusion_layers.append(nn.BatchNorm1d(128))
        fusion_layers.append(make_activation(activation))
        if dropout > 0.0:
            fusion_layers.append(nn.Dropout(dropout))
        self.fusion = nn.Sequential(*fusion_layers)
        self.axis_head = nn.Linear(128, 3)
        self.rpm_head = nn.Linear(128, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse flattened coordinates, temporal CNN features, and frame differences."""
        diffs = inputs_11x39[:, 1:, :] - inputs_11x39[:, :-1, :]
        mlp_features = self.mlp_branch(torch.cat([inputs_11x39.reshape(inputs_11x39.shape[0], -1), diffs.reshape(diffs.shape[0], -1)], dim=-1))
        temporal_features = self.temporal_stem(inputs_11x39.transpose(1, 2))
        temporal_features = self.temporal_blocks(temporal_features)
        temporal_features = torch.cat(
            [self.temporal_avg_pool(temporal_features), self.temporal_max_pool(temporal_features)],
            dim=1,
        ).flatten(1)
        temporal_features = self.temporal_head(temporal_features)
        diff_features = self.diff_stem(diffs.transpose(1, 2))
        diff_features = self.diff_blocks(diff_features)
        diff_features = torch.cat([self.diff_avg_pool(diff_features), self.diff_max_pool(diff_features)], dim=1).flatten(1)
        diff_features = self.diff_head(diff_features)
        features = self.fusion(torch.cat([mlp_features, temporal_features, diff_features], dim=-1))
        axis = F.normalize(self.axis_head(features), dim=-1)
        rpm = self.rpm_head(features)
        return torch.cat([axis, rpm], dim=-1)


class PhysicsHybridCNN1DSpinRegressor(nn.Module):
    """Experimental model that augments CNN features with physics-derived omega."""

    def __init__(
        self,
        in_channels: int,
        dropout: float = 0.1,
        activation: str = "silu",
        use_batchnorm: bool = False,
    ) -> None:
        super().__init__()
        self.raw_backbone = CNN1DSpinRegressor(
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
        self.raw_backbone.axis_head = nn.Identity()
        self.raw_backbone.rpm_head = nn.Identity()

        physics_layers: List[nn.Module] = [
            nn.Conv1d(3, 32, kernel_size=5, padding=2),
        ]
        if use_batchnorm:
            physics_layers.append(nn.BatchNorm1d(32))
        physics_layers.append(make_activation(activation))
        if dropout > 0.0:
            physics_layers.append(nn.Dropout(dropout))
        physics_layers.append(nn.Conv1d(32, 64, kernel_size=5, padding=2))
        if use_batchnorm:
            physics_layers.append(nn.BatchNorm1d(64))
        physics_layers.append(make_activation(activation))
        physics_layers.append(nn.AdaptiveAvgPool1d(1))
        self.physics_conv = nn.Sequential(*physics_layers)

        physics_summary_dim = 64 + 11
        self.physics_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(physics_summary_dim, 128),
            make_activation(activation),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

        fusion_layers: List[nn.Module] = [nn.Linear(128 + 128, 256)]
        if use_batchnorm:
            fusion_layers.append(nn.BatchNorm1d(256))
        fusion_layers.append(make_activation(activation))
        if dropout > 0.0:
            fusion_layers.append(nn.Dropout(dropout))
        fusion_layers.append(nn.Linear(256, 128))
        if use_batchnorm:
            fusion_layers.append(nn.BatchNorm1d(128))
        fusion_layers.append(make_activation(activation))
        if dropout > 0.0:
            fusion_layers.append(nn.Dropout(dropout))
        self.fusion = nn.Sequential(*fusion_layers)
        self.axis_head = nn.Linear(128, 3)
        self.rpm_head = nn.Linear(128, 1)

    def forward(
        self,
        inputs_11x39: torch.Tensor,
        *,
        raw_inputs_11x39: torch.Tensor | None = None,
        time_s: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict spin after fusing CNN features and estimated omega summaries."""
        raw_features = inputs_11x39.transpose(1, 2)
        raw_features = self.raw_backbone.features(raw_features)
        raw_features = self.raw_backbone.head(raw_features)

        omega_seq = compute_physics_omega_sequence(
            raw_inputs_11x39 if raw_inputs_11x39 is not None else inputs_11x39,
            time_s=time_s,
        )
        omega_conv = self.physics_conv(omega_seq.transpose(1, 2)).flatten(1)
        omega_mean = omega_seq.mean(dim=1)
        omega_std = omega_seq.std(dim=1, unbiased=False)
        omega_abs_mean = omega_seq.abs().mean(dim=1)
        omega_mag_mean = torch.linalg.norm(omega_seq, dim=-1).mean(dim=1, keepdim=True)
        omega_mag_std = torch.linalg.norm(omega_seq, dim=-1).std(dim=1, unbiased=False, keepdim=True)
        physics_summary = torch.cat([omega_mean, omega_std, omega_abs_mean, omega_mag_mean, omega_mag_std], dim=-1)
        physics_features = self.physics_head(torch.cat([omega_conv, physics_summary], dim=-1))

        fused = self.fusion(torch.cat([raw_features, physics_features], dim=-1))
        axis = F.normalize(self.axis_head(fused), dim=-1)
        rpm = self.rpm_head(fused)
        return torch.cat([axis, rpm], dim=-1)


@dataclass
class EpochResult:
    """Average loss values returned for one training or validation epoch."""

    loss: float
    axis_loss: float
    rpm_loss: float


def build_model(
    model_name: str,
    *,
    input_dim: int,
    in_channels: int,
    dropout: float,
    activation: str,
    use_batchnorm: bool,
    rpm_mean: float,
    rpm_std: float,
) -> nn.Module:
    """Instantiate the requested model architecture."""
    if model_name == "mlp":
        return MLPSpinRegressor(
            input_dim=input_dim,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
    if model_name == "cnn1d":
        return CNN1DSpinRegressor(
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
    if model_name == "rescnn1d":
        return ResidualDilatedCNN1DSpinRegressor(
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
    if model_name == "cnnmlp":
        return CNNMLPFusionSpinRegressor(
            input_dim=input_dim,
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
    if model_name == "egnn":
        return TemporalEGNNSpinRegressor(
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
        )
    if model_name == "physhybrid":
        return PhysicsHybridCNN1DSpinRegressor(
            in_channels=in_channels,
            dropout=dropout,
            activation=activation,
            use_batchnorm=use_batchnorm,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def decode_rpm_standardized_torch(
    rpm_scaled: torch.Tensor,
    *,
    rpm_transform: str,
    transform_mean: float,
    transform_std: float,
) -> torch.Tensor:
    """Undo RPM standardisation inside the PyTorch graph."""
    transformed = rpm_scaled * float(transform_std) + float(transform_mean)
    key = str(rpm_transform).lower()
    if key == "raw":
        return transformed
    if key == "log":
        return torch.exp(transformed)
    raise ValueError(f"Unsupported rpm_transform: {rpm_transform}")


def decode_rpm_standardized_numpy(
    rpm_scaled: np.ndarray,
    *,
    rpm_transform: str,
    transform_mean: float,
    transform_std: float,
) -> np.ndarray:
    """Undo RPM standardisation for NumPy metric calculation."""
    transformed = np.asarray(rpm_scaled, dtype=np.float64) * float(transform_std) + float(transform_mean)
    key = str(rpm_transform).lower()
    if key == "raw":
        return transformed.astype(np.float32)
    if key == "log":
        return np.exp(transformed).astype(np.float32)
    raise ValueError(f"Unsupported rpm_transform: {rpm_transform}")


def compute_losses(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    *,
    axis_weight: float,
    rpm_weight: float,
    axis_loss_name: str,
    rpm_loss_name: str,
    rpm_transform: str,
    rpm_mean: float,
    rpm_std: float,
    raw_rpm_mean: float,
    raw_rpm_std: float,
    rpm_raw_mix_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute total, spin-axis, and RPM losses for one batch."""
    target_axis = F.normalize(targets[:, :3], dim=-1)
    pred_axis = F.normalize(predictions[:, :3], dim=-1)
    cosine_term = 1.0 - torch.sum(pred_axis * target_axis, dim=-1).clamp(-1.0, 1.0)
    axis_mse = F.mse_loss(pred_axis, target_axis)
    axis_key = str(axis_loss_name).lower()
    if axis_key == "cosine_mse":
        axis_loss = 0.5 * cosine_term.mean() + 0.5 * axis_mse
    elif axis_key == "cosine":
        axis_loss = cosine_term.mean()
    elif axis_key == "mse":
        axis_loss = axis_mse
    else:
        raise ValueError(f"Unsupported axis loss: {axis_loss_name}")

    rpm_key = str(rpm_loss_name).lower()
    if rpm_key == "smoothl1":
        rpm_loss = F.smooth_l1_loss(predictions[:, 3], targets[:, 3])
    elif rpm_key == "mse":
        rpm_loss = F.mse_loss(predictions[:, 3], targets[:, 3])
    elif rpm_key == "mae":
        rpm_loss = F.l1_loss(predictions[:, 3], targets[:, 3])
    elif rpm_key == "lograw_mse":
        log_loss = F.mse_loss(predictions[:, 3], targets[:, 3])
        pred_raw = decode_rpm_standardized_torch(
            predictions[:, 3],
            rpm_transform=rpm_transform,
            transform_mean=rpm_mean,
            transform_std=rpm_std,
        )
        true_raw = decode_rpm_standardized_torch(
            targets[:, 3],
            rpm_transform=rpm_transform,
            transform_mean=rpm_mean,
            transform_std=rpm_std,
        )
        pred_raw_std = (pred_raw - float(raw_rpm_mean)) / max(float(raw_rpm_std), 1.0e-8)
        true_raw_std = (true_raw - float(raw_rpm_mean)) / max(float(raw_rpm_std), 1.0e-8)
        raw_loss = F.mse_loss(pred_raw_std, true_raw_std)
        rpm_loss = log_loss + float(rpm_raw_mix_weight) * raw_loss
    else:
        raise ValueError(f"Unsupported RPM loss: {rpm_loss_name}")
    total_loss = axis_weight * axis_loss + rpm_weight * rpm_loss
    return total_loss, axis_loss, rpm_loss


def run_epoch(
    model: nn.Module,
    loader: Iterable[Dict[str, torch.Tensor]],
    *,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scheduler_step_per_batch: bool = False,
    device: torch.device,
    axis_weight: float,
    rpm_weight: float,
    axis_loss_name: str,
    rpm_loss_name: str,
    rpm_transform: str,
    rpm_mean: float,
    rpm_std: float,
    raw_rpm_mean: float,
    raw_rpm_std: float,
    rpm_raw_mix_weight: float,
) -> EpochResult:
    """Run one training or evaluation epoch over a DataLoader."""
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_axis_loss = 0.0
    total_rpm_loss = 0.0
    total_items = 0

    for batch in loader:
        inputs = batch["inputs_11x39"].to(device)
        raw_inputs = batch["raw_inputs_11x39"].to(device)
        time_s = batch["time_s"].to(device)
        targets = batch["targets_4"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        predictions = model(inputs, raw_inputs_11x39=raw_inputs, time_s=time_s)
        loss, axis_loss, rpm_loss = compute_losses(
            predictions,
            targets,
            axis_weight=axis_weight,
            rpm_weight=rpm_weight,
            axis_loss_name=axis_loss_name,
            rpm_loss_name=rpm_loss_name,
            rpm_transform=rpm_transform,
            rpm_mean=rpm_mean,
            rpm_std=rpm_std,
            raw_rpm_mean=raw_rpm_mean,
            raw_rpm_std=raw_rpm_std,
            rpm_raw_mix_weight=rpm_raw_mix_weight,
        )

        if training:
            loss.backward()
            optimizer.step()
            if scheduler is not None and scheduler_step_per_batch:
                scheduler.step()

        batch_size = inputs.shape[0]
        total_items += batch_size
        total_loss += float(loss.detach().cpu()) * batch_size
        total_axis_loss += float(axis_loss.detach().cpu()) * batch_size
        total_rpm_loss += float(rpm_loss.detach().cpu()) * batch_size

    divisor = max(total_items, 1)
    return EpochResult(
        loss=total_loss / divisor,
        axis_loss=total_axis_loss / divisor,
        rpm_loss=total_rpm_loss / divisor,
    )


def evaluate_split(
    model: nn.Module,
    loader: Iterable[Dict[str, torch.Tensor]],
    *,
    device: torch.device,
    rpm_mean: float,
    rpm_std: float,
    rpm_transform: str,
    raw_rpm_mean: float,
    raw_rpm_std: float,
    axis_weight: float,
    rpm_weight: float,
    axis_loss_name: str,
    rpm_loss_name: str,
    rpm_raw_mix_weight: float,
) -> Dict[str, float]:
    """Evaluate one split and return losses plus physical error metrics."""
    model.eval()

    total_loss = 0.0
    total_axis_loss = 0.0
    total_rpm_loss = 0.0
    total_items = 0

    axis_errors_deg: List[np.ndarray] = []
    rpm_abs_errors: List[np.ndarray] = []
    rpm_sq_errors: List[np.ndarray] = []
    rpm_pct_errors: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs_11x39"].to(device)
            raw_inputs = batch["raw_inputs_11x39"].to(device)
            time_s = batch["time_s"].to(device)
            targets = batch["targets_4"].to(device)
            predictions = model(inputs, raw_inputs_11x39=raw_inputs, time_s=time_s)
            loss, axis_loss, rpm_loss = compute_losses(
                predictions,
                targets,
                axis_weight=axis_weight,
                rpm_weight=rpm_weight,
                axis_loss_name=axis_loss_name,
                rpm_loss_name=rpm_loss_name,
                rpm_transform=rpm_transform,
                rpm_mean=rpm_mean,
                rpm_std=rpm_std,
                raw_rpm_mean=raw_rpm_mean,
                raw_rpm_std=raw_rpm_std,
                rpm_raw_mix_weight=rpm_raw_mix_weight,
            )

            batch_size = inputs.shape[0]
            total_items += batch_size
            total_loss += float(loss.detach().cpu()) * batch_size
            total_axis_loss += float(axis_loss.detach().cpu()) * batch_size
            total_rpm_loss += float(rpm_loss.detach().cpu()) * batch_size

            pred_axis = F.normalize(predictions[:, :3], dim=-1)
            true_axis = F.normalize(targets[:, :3], dim=-1)
            cos_sim = torch.sum(pred_axis * true_axis, dim=-1).clamp(-1.0, 1.0)
            axis_deg = torch.rad2deg(torch.arccos(cos_sim)).cpu().numpy()
            axis_errors_deg.append(axis_deg)

            pred_rpm = decode_rpm_standardized_numpy(
                predictions[:, 3].cpu().numpy(),
                rpm_transform=rpm_transform,
                transform_mean=rpm_mean,
                transform_std=rpm_std,
            )
            true_rpm = decode_rpm_standardized_numpy(
                targets[:, 3].cpu().numpy(),
                rpm_transform=rpm_transform,
                transform_mean=rpm_mean,
                transform_std=rpm_std,
            )
            abs_err = np.abs(pred_rpm - true_rpm)
            rpm_abs_errors.append(abs_err)
            rpm_sq_errors.append(abs_err**2)
            rpm_pct_errors.append(abs_err / np.maximum(np.abs(true_rpm), 1.0e-6) * 100.0)

    divisor = max(total_items, 1)
    axis_all = np.concatenate(axis_errors_deg) if axis_errors_deg else np.zeros(1, dtype=np.float32)
    rpm_abs_all = np.concatenate(rpm_abs_errors) if rpm_abs_errors else np.zeros(1, dtype=np.float32)
    rpm_sq_all = np.concatenate(rpm_sq_errors) if rpm_sq_errors else np.zeros(1, dtype=np.float32)
    rpm_pct_all = np.concatenate(rpm_pct_errors) if rpm_pct_errors else np.zeros(1, dtype=np.float32)

    return {
        "loss": total_loss / divisor,
        "axis_loss": total_axis_loss / divisor,
        "rpm_loss": total_rpm_loss / divisor,
        "axis_mean_deg": float(np.mean(axis_all)),
        "axis_median_deg": float(np.median(axis_all)),
        "axis_p95_deg": float(np.percentile(axis_all, 95.0)),
        "rpm_mae": float(np.mean(rpm_abs_all)),
        "rpm_rmse": float(np.sqrt(np.mean(rpm_sq_all))),
        "rpm_mape_pct": float(np.mean(rpm_pct_all)),
    }


def parse_args() -> argparse.Namespace:
    """Parse training hyperparameters and input/output paths."""
    parser = argparse.ArgumentParser(description="Train MLP or 1D CNN on per-case spin tables.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("C:/Users/User/Downloads/INDIVIDUAL_PROJECT_UPDATED/INDIVIDUAL PROJECT/synthetic/machine learning/out/dataset"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("C:/Users/User/Downloads/INDIVIDUAL_PROJECT_UPDATED/INDIVIDUAL PROJECT/synthetic/machine learning/out/training_default"),
    )
    parser.add_argument("--model", choices=("mlp", "cnn1d", "rescnn1d", "cnnmlp", "egnn", "physhybrid"), default="cnn1d")
    parser.add_argument("--optimizer", choices=("adam", "adamw", "sgd"), default="adamw")
    parser.add_argument("--activation", choices=("relu", "gelu", "silu"), default="silu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--scheduler", choices=("none", "cosine", "onecycle"), default="none")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--min-lr-scale", type=float, default=0.05)
    parser.add_argument("--onecycle-pct-start", type=float, default=0.3)
    parser.add_argument("--max-learning-rate", type=float, default=None)
    parser.add_argument("--axis-weight", type=float, default=1.0)
    parser.add_argument("--rpm-weight", type=float, default=1.0)
    parser.add_argument("--rpm-target-transform", choices=("raw", "log"), default="raw")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--use-batchnorm", choices=("true", "false"), default="false")
    parser.add_argument("--axis-loss", choices=("cosine_mse", "cosine", "mse"), default="cosine")
    parser.add_argument("--rpm-loss", choices=("smoothl1", "mse", "mae", "lograw_mse"), default="smoothl1")
    parser.add_argument("--rpm-raw-mix-weight", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--extrap-low-limit", type=int, default=None)
    parser.add_argument("--extrap-high-limit", type=int, default=None)
    parser.add_argument("--train-weighted-sampling", choices=("true", "false"), default="false")
    parser.add_argument("--train-boundary-low-max", type=float, default=None)
    parser.add_argument("--train-boundary-high-min", type=float, default=None)
    parser.add_argument("--train-boundary-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda`` into a PyTorch device."""
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_bool_flag(value: str) -> bool:
    """Parse common true/false strings used by command-line flags."""
    key = str(value).strip().lower()
    if key in {"true", "1", "yes", "y"}:
        return True
    if key in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean flag value: {value}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_name: str,
    epochs: int,
    steps_per_epoch: int,
    learning_rate: float,
    warmup_epochs: int,
    min_lr_scale: float,
    onecycle_pct_start: float,
    max_learning_rate: Optional[float],
) -> Tuple[Optional[torch.optim.lr_scheduler.LRScheduler], bool]:
    """Create the requested learning-rate scheduler and its stepping mode."""
    scheduler_key = str(scheduler_name).lower()
    if scheduler_key == "none":
        return None, False
    if scheduler_key == "cosine":
        total_epochs = max(int(epochs), 1)
        warmup = max(0, min(int(warmup_epochs), total_epochs - 1))
        min_scale = max(0.0, float(min_lr_scale))

        def lr_lambda(epoch_idx: int) -> float:
            epoch = int(epoch_idx)
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            if total_epochs <= warmup:
                return 1.0
            progress = float(epoch - warmup) / float(max(total_epochs - warmup - 1, 1))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return float(min_scale + (1.0 - min_scale) * cosine)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda), False
    if scheduler_key == "onecycle":
        max_lr = float(max_learning_rate) if max_learning_rate is not None else float(learning_rate) * 10.0
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=max(int(epochs), 1),
            steps_per_epoch=max(int(steps_per_epoch), 1),
            pct_start=float(onecycle_pct_start),
            anneal_strategy="cos",
            div_factor=max(max_lr / max(float(learning_rate), 1.0e-12), 1.0),
            final_div_factor=max(1.0 / max(float(min_lr_scale), 1.0e-6), 1.0),
        )
        return scheduler, True
    raise ValueError(f"Unsupported scheduler: {scheduler_name}")


def serialize_config(args: argparse.Namespace) -> Dict[str, object]:
    """Convert parsed arguments into a JSON/checkpoint-safe config dictionary."""
    config: Dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            config[key] = str(value)
        else:
            config[key] = value
    return config


def main() -> int:
    """Command-line entry point for model training and checkpoint export."""
    args = parse_args()
    seed_everything(int(args.seed))
    device = resolve_device(args.device)

    loaders, stats = create_split_loaders(
        args.dataset_dir,
        batch_size=int(args.batch_size),
        standardize_inputs=True,
        standardize_rpm=True,
        num_workers=int(args.num_workers),
        rpm_transform=str(args.rpm_target_transform),
        train_weighted_sampling=parse_bool_flag(args.train_weighted_sampling),
        train_boundary_low_max=None if args.train_boundary_low_max is None else float(args.train_boundary_low_max),
        train_boundary_high_min=None if args.train_boundary_high_min is None else float(args.train_boundary_high_min),
        train_boundary_weight=float(args.train_boundary_weight),
        split_limits={
            "train": int(args.train_limit) if args.train_limit is not None else None,
            "val": int(args.val_limit) if args.val_limit is not None else None,
            "test": int(args.test_limit) if args.test_limit is not None else None,
            "extrap_low": int(args.extrap_low_limit) if args.extrap_low_limit is not None else None,
            "extrap_high": int(args.extrap_high_limit) if args.extrap_high_limit is not None else None,
        },
    )

    sample_batch = next(iter(loaders["train"]))
    _, time_steps, feature_dim = sample_batch["inputs_11x39"].shape
    use_batchnorm = parse_bool_flag(args.use_batchnorm)
    model = build_model(
        args.model,
        input_dim=int(time_steps * feature_dim),
        in_channels=int(feature_dim),
        dropout=float(args.dropout),
        activation=str(args.activation),
        use_batchnorm=use_batchnorm,
        rpm_mean=float(stats["raw_rpm_mean"]),
        rpm_std=float(stats["raw_rpm_std"]),
    ).to(device)
    if args.init_checkpoint is not None:
        checkpoint = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    optimizer_name = str(args.optimizer).lower()
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
        )
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
        )
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(args.learning_rate),
            weight_decay=float(args.weight_decay),
            momentum=0.9,
            nesterov=True,
        )
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    scheduler, scheduler_step_per_batch = build_scheduler(
        optimizer,
        scheduler_name=str(args.scheduler),
        epochs=int(args.epochs),
        steps_per_epoch=len(loaders["train"]),
        learning_rate=float(args.learning_rate),
        warmup_epochs=int(args.warmup_epochs),
        min_lr_scale=float(args.min_lr_scale),
        onecycle_pct_start=float(args.onecycle_pct_start),
        max_learning_rate=None if args.max_learning_rate is None else float(args.max_learning_rate),
    )

    output_dir = args.output_dir / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    config_json = serialize_config(args)

    best_val_loss = math.inf
    best_epoch = -1
    epochs_without_improvement = 0
    history: List[Dict[str, float | int]] = []

    training_started = time.time()
    for epoch in range(1, int(args.epochs) + 1):
        train_result = run_epoch(
            model,
            loaders["train"],
            optimizer=optimizer,
            scheduler=scheduler,
            scheduler_step_per_batch=scheduler_step_per_batch,
            device=device,
            axis_weight=float(args.axis_weight),
            rpm_weight=float(args.rpm_weight),
            axis_loss_name=str(args.axis_loss),
            rpm_loss_name=str(args.rpm_loss),
            rpm_transform=str(stats["rpm_transform"]),
            rpm_mean=float(stats["rpm_mean"]),
            rpm_std=float(stats["rpm_std"]),
            raw_rpm_mean=float(stats["raw_rpm_mean"]),
            raw_rpm_std=float(stats["raw_rpm_std"]),
            rpm_raw_mix_weight=float(args.rpm_raw_mix_weight),
        )
        val_metrics = evaluate_split(
            model,
            loaders["val"],
            device=device,
            rpm_mean=float(stats["rpm_mean"]),
            rpm_std=float(stats["rpm_std"]),
            rpm_transform=str(stats["rpm_transform"]),
            raw_rpm_mean=float(stats["raw_rpm_mean"]),
            raw_rpm_std=float(stats["raw_rpm_std"]),
            axis_weight=float(args.axis_weight),
            rpm_weight=float(args.rpm_weight),
            axis_loss_name=str(args.axis_loss),
            rpm_loss_name=str(args.rpm_loss),
            rpm_raw_mix_weight=float(args.rpm_raw_mix_weight),
        )

        epoch_record: Dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_result.loss,
            "train_axis_loss": train_result.axis_loss,
            "train_rpm_loss": train_result.rpm_loss,
            "val_loss": float(val_metrics["loss"]),
            "val_axis_mean_deg": float(val_metrics["axis_mean_deg"]),
            "val_rpm_mae": float(val_metrics["rpm_mae"]),
            "val_rpm_mape_pct": float(val_metrics["rpm_mape_pct"]),
            "val_selection_score": float(val_metrics["axis_mean_deg"] + val_metrics["rpm_mape_pct"]),
        }
        history.append(epoch_record)
        if scheduler is not None and not scheduler_step_per_batch:
            scheduler.step()
        epoch_record["learning_rate"] = float(optimizer.param_groups[0]["lr"])
        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_result.loss:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_axis_mean_deg={val_metrics['axis_mean_deg']:.6f} "
            f"val_rpm_mae={val_metrics['rpm_mae']:.6f} "
            f"lr={optimizer.param_groups[0]['lr']:.8f} "
            f"val_score={(val_metrics['axis_mean_deg'] + val_metrics['rpm_mape_pct']):.6f}"
        )

        if float(val_metrics["loss"]) < best_val_loss:
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            epochs_without_improvement = 0
            checkpoint = {
                "model_name": args.model,
                "model_state_dict": model.state_dict(),
                "config": config_json,
                "stats": {
                    "input_mean": np.asarray(stats["input_mean"]).tolist(),
                    "input_std": np.asarray(stats["input_std"]).tolist(),
                    "rpm_mean": float(stats["rpm_mean"]),
                    "rpm_std": float(stats["rpm_std"]),
                    "raw_rpm_mean": float(stats["raw_rpm_mean"]),
                    "raw_rpm_std": float(stats["raw_rpm_std"]),
                    "log_rpm_mean": float(stats["log_rpm_mean"]),
                    "log_rpm_std": float(stats["log_rpm_std"]),
                    "rpm_transform": str(stats["rpm_transform"]),
                },
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
            }
            torch.save(checkpoint, output_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= int(args.patience):
            print(f"Early stopping at epoch {epoch} after {epochs_without_improvement} epochs without improvement.")
            break

    best_checkpoint = torch.load(output_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best_checkpoint["model_state_dict"])

    evaluation = {}
    for split_name in ("val", "test", "extrap_low", "extrap_high"):
        evaluation[split_name] = evaluate_split(
            model,
            loaders[split_name],
            device=device,
            rpm_mean=float(stats["rpm_mean"]),
            rpm_std=float(stats["rpm_std"]),
            rpm_transform=str(stats["rpm_transform"]),
            raw_rpm_mean=float(stats["raw_rpm_mean"]),
            raw_rpm_std=float(stats["raw_rpm_std"]),
            axis_weight=float(args.axis_weight),
            rpm_weight=float(args.rpm_weight),
            axis_loss_name=str(args.axis_loss),
            rpm_loss_name=str(args.rpm_loss),
            rpm_raw_mix_weight=float(args.rpm_raw_mix_weight),
        )

    evaluation["selection_score"] = {
        split: float(metrics["axis_mean_deg"] + metrics["rpm_mape_pct"])
        for split, metrics in evaluation.items()
    }

    summary = {
        "model": args.model,
        "device": str(device),
        "dataset_dir": str(args.dataset_dir),
        "output_dir": str(output_dir),
        "config": config_json,
        "train_stats": {
            "rpm_mean": float(stats["rpm_mean"]),
            "rpm_std": float(stats["rpm_std"]),
            "raw_rpm_mean": float(stats["raw_rpm_mean"]),
            "raw_rpm_std": float(stats["raw_rpm_std"]),
            "log_rpm_mean": float(stats["log_rpm_mean"]),
            "log_rpm_std": float(stats["log_rpm_std"]),
            "rpm_transform": str(stats["rpm_transform"]),
        },
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_selection_score": float(evaluation["selection_score"]["val"]),
        "elapsed_seconds": time.time() - training_started,
        "evaluation": evaluation,
    }

    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
Train and evaluate the spin-rate CNN/MLP models from structured case-table data.
"""
