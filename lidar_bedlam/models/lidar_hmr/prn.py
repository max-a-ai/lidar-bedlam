"""Pose regression network (PRN) of LiDAR-HMR: points -> 15 joints.

The PTv2 backbone labels every point with a body part and votes an
offset to its joint; the soft vote pools the offsets per part, and a
two-layer self-attention over the joints plus the points refines them.
The original pools with a Python loop over the batch and boolean masks;
here it is one masked weighted mean, so the shapes stay static.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F  # noqa: N812

from lidar_bedlam.models.lidar_hmr.ptv2 import (
    DEC_CHANNELS,
    DEFAULT_CAPS,
    NUM_CLASSES,
    PointTransformerV2,
)

NUM_JOINTS = 15
FEATURE_DIM = DEC_CHANNELS[0]  # 48
KPT_EMBED = 32
KPTR_DIM = FEATURE_DIM + 3  # 51
KPTR_HEADS = 3
#: a point votes when its background probability is below this and its
#: best part probability above the second value
VOTE_BACKGROUND_MAX = 0.6
VOTE_CONFIDENCE_MIN = 0.6


class PointHead(nn.Module):
    """Per-point MLP on the features with the global max and mean."""

    def __init__(self, input_dim: int, out_dim: int) -> None:
        super().__init__()
        self.convs1 = nn.Conv1d(input_dim * 3, input_dim * 2, 1)
        self.convs2 = nn.Conv1d(input_dim * 2, input_dim, 1)
        self.convs3 = nn.Conv1d(input_dim, out_dim, 1)
        self.bns1 = nn.BatchNorm1d(input_dim * 2)
        self.bns2 = nn.BatchNorm1d(input_dim)

    def forward(self, x: Tensor, x_max: Tensor, x_mean: Tensor) -> Tensor:
        """x (B, C, N) with its pooled (B, C) statistics -> (B, out, N)."""
        n = x.shape[-1]
        x = torch.cat(
            [
                x,
                x_max[..., None].expand(-1, -1, n),
                x_mean[..., None].expand(-1, -1, n),
            ],
            dim=1,
        )
        x = F.relu(self.bns1(self.convs1(x)))
        x = F.relu(self.bns2(self.convs2(x)))
        out: Tensor = self.convs3(x)
        return out


class ResidualSelfAttention(nn.Module):
    """Self-attention whose output is added to its input (LPFormer)."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        """x (B, L, C) -> (B, L, C)."""
        b, n, c = x.shape
        q = self.query(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        k = self.key(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        v = self.value(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(b, n, c) + x


def soft_vote(seg: Tensor, reg: Tensor, xyz: Tensor) -> Tensor:
    """Joints (B, 15, 3) as the confidence-weighted mean of the voted
    positions ``xyz + reg`` over the points assigned to each part.

    seg (B, 16, N) are the part logits (last class = background) and reg
    (B, 3, N) the voted offsets.
    """
    prob = torch.softmax(seg.transpose(1, 2), dim=2)  # (B, N, 16)
    confident = prob.amax(2) > VOTE_CONFIDENCE_MIN
    voting = (prob[..., -1] < VOTE_BACKGROUND_MAX) & confident
    weight = prob[..., :NUM_JOINTS] * voting[..., None]  # (B, N, 15)
    votes = reg.transpose(1, 2) + xyz  # (B, N, 3)
    total = weight.sum(1)  # (B, 15)
    pose = torch.einsum("bnj,bnc->bjc", weight, votes)
    return pose / (total[..., None] + 1e-8)


class Prn(nn.Module):
    """Backbone, vote heads and the keypoint refinement transformer."""

    def __init__(self, caps: tuple[int, ...] = DEFAULT_CAPS) -> None:
        super().__init__()
        self.encoder = PointTransformerV2(caps)
        self.reg = PointHead(FEATURE_DIM, 3)
        self.seg = PointHead(FEATURE_DIM, NUM_CLASSES)
        self.kpt_embedding = nn.Embedding(NUM_JOINTS, KPT_EMBED)
        self.kpt_linear = nn.Linear(KPT_EMBED + 3, FEATURE_DIM)
        self.KPTR = nn.Sequential(
            ResidualSelfAttention(KPTR_DIM, KPTR_HEADS),
            ResidualSelfAttention(KPTR_DIM, KPTR_HEADS),
        )
        self.mlp_xyz = nn.Sequential(
            nn.Linear(KPTR_DIM, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.Linear(8, 3),
        )

    def forward(self, xyz: Tensor) -> dict[str, Tensor]:
        """Joints before (``pose_r``) and after refinement (``pose``), the
        point features (B, N, 48) and the part logits of xyz (B, N, 3)."""
        b, n = xyz.shape[:2]
        seg_logits, feat = self.encoder(xyz)  # (B, N, 16), (B, N, 48)
        feat_t = feat.transpose(1, 2)  # (B, 48, N)
        x_max = feat_t.amax(-1)
        x_mean = feat_t.mean(-1)
        reg = self.reg(feat_t, x_max, x_mean)
        seg = self.seg(feat_t, x_max, x_mean)
        pose_r = soft_vote(seg, reg, xyz)
        ids = torch.arange(NUM_JOINTS, device=xyz.device)
        emb = self.kpt_embedding(ids)[None].expand(b, -1, -1)
        kpt = self.kpt_linear(torch.cat([pose_r, emb], dim=-1))
        tokens = torch.cat(
            [torch.cat([pose_r, kpt], dim=-1), torch.cat([xyz, feat], dim=-1)],
            dim=1,
        )
        refined = self.mlp_xyz(self.KPTR(tokens))[:, :NUM_JOINTS, :3]
        return {
            "pose_r": pose_r,
            "pose": refined,
            "feat": feat,
            "seg": seg_logits,
        }
