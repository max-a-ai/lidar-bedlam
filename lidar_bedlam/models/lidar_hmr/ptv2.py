"""Point Transformer V2 of LiDAR-HMR's pose network, padded-batch layout.

A port of the backbone the release weights were trained with (the
``pct_pose.encoder`` of LiDAR-HMR, itself Pointcept's PTv2 with grouped
vector attention and grid pooling). The original keeps every batch as one
concatenated point list with ``offset`` boundaries and needs the
``pointops`` CUDA extension for kNN / grouping and ``torch_geometric`` for
voxel ids. This port keeps ``(B, M, ·)`` tensors with a validity mask per
row, so every op is plain PyTorch with static shapes: the pooled stages
are padded to a fixed capacity per sample, which makes the whole network
CUDA-graph capturable and exportable.

Parameter names mirror the original module tree, so its state dict loads
unchanged. Numerics match the original up to float summation order; the
only approximation is the pooling capacity: a sample with more occupied
voxels than ``caps[stage]`` merges the surplus into the last slot
(``overflow`` reports how many samples that touched).
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

#: stage configuration of the LiDAR-HMR PRN encoder
PATCH_CHANNELS, PATCH_GROUPS, PATCH_NEIGHBOURS = 48, 6, 8
ENC_DEPTHS = (2, 2, 2, 2)
ENC_CHANNELS = (16, 32, 64, 128)
ENC_GROUPS = (2, 4, 8, 16)
DEC_CHANNELS = (48, 96, 192, 384)
DEC_GROUPS = (6, 12, 24, 48)
GRID_SIZES = (0.06, 0.12, 0.24, 0.48)
NEIGHBOURS = 16
NUM_CLASSES = 16  # 15 keypoints + background
#: padded capacity of the four pooled stages (max occupied voxels per
#: person seen on Waymo: 430 / 156 / 45 / 12 at 1024 input points)
DEFAULT_CAPS = (512, 192, 64, 16)
_VOXEL_BITS = 21
_INVALID_KEY = 1 << 62


class Points(NamedTuple):
    """One stage of a padded batch."""

    coord: Tensor  # (B, M, 3)
    feat: Tensor  # (B, M, C)
    valid: Tensor  # (B, M) bool


def knn(coord: Tensor, valid: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """``k`` nearest valid rows of every row: indices (B, M, k) and a
    float mask that is 0 where fewer than ``k`` valid rows exist.

    Matches ``pointops.knn_query``: the row itself comes first (distance
    0) and missing neighbours are placeholders (the original uses -1).
    """
    # explicit squared differences per axis: exact like pointops (the
    # matmul form of cdist loses near-ties, its exact kernel is ~10x slower)
    x = coord.float()
    d2 = (x[:, :, None, 0] - x[:, None, :, 0]).square()
    d2 = d2 + (x[:, :, None, 1] - x[:, None, :, 1]).square()
    d2 = d2 + (x[:, :, None, 2] - x[:, None, :, 2]).square()
    d2 = d2.masked_fill(~valid[:, None, :], float("inf"))
    near, idx = d2.topk(k, dim=-1, largest=False)
    return idx, torch.isfinite(near).to(coord.dtype)


def gather_rows(x: Tensor, idx: Tensor) -> Tensor:
    """x (B, M, C) gathered at idx (B, Q, k) -> (B, Q, k, C)."""
    b, q, k = idx.shape
    flat = idx.reshape(b, q * k, 1).expand(-1, -1, x.shape[-1])
    return x.gather(1, flat).reshape(b, q, k, x.shape[-1])


class PointBatchNorm(nn.Module):
    """BatchNorm1d over the channel axis of any (..., C) tensor."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: Tensor) -> Tensor:
        """Per-channel normalisation (an affine map in eval mode)."""
        shape = x.shape
        out: Tensor = self.norm(x.reshape(-1, shape[-1]))
        return out.reshape(shape)


class GroupedLinear(nn.Module):
    """Channel-wise weights summed within each group -> (..., groups)."""

    def __init__(self, in_features: int, groups: int) -> None:
        super().__init__()
        self.groups = groups
        self.weight = nn.Parameter(torch.empty(1, in_features))

    def forward(self, x: Tensor) -> Tensor:
        """Weighted group sums."""
        y = x * self.weight
        return y.reshape(*x.shape[:-1], self.groups, -1).sum(-1)


class GroupedVectorAttention(nn.Module):
    """Grouped vector attention over the kNN of every point."""

    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.groups = groups
        self.linear_q = nn.Sequential(
            nn.Linear(channels, channels), PointBatchNorm(channels), nn.ReLU()
        )
        self.linear_k = nn.Sequential(
            nn.Linear(channels, channels), PointBatchNorm(channels), nn.ReLU()
        )
        self.linear_v = nn.Linear(channels, channels)
        self.linear_p_bias = nn.Sequential(
            nn.Linear(3, channels),
            PointBatchNorm(channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
        )
        self.weight_encoding = nn.Sequential(
            GroupedLinear(channels, groups),
            PointBatchNorm(groups),
            nn.ReLU(),
            nn.Linear(groups, groups),
        )

    def forward(
        self, feat: Tensor, coord: Tensor, idx: Tensor, mask: Tensor
    ) -> Tensor:
        """Attend over the neighbours ``idx`` (B, M, k) with their mask."""
        query = self.linear_q(feat)
        key = gather_rows(self.linear_k(feat), idx) * mask[..., None]
        value = gather_rows(self.linear_v(feat), idx) * mask[..., None]
        pos = (gather_rows(coord, idx) - coord[:, :, None]) * mask[..., None]
        relation = key - query[:, :, None]
        peb = self.linear_p_bias(pos)
        relation = relation + peb
        value = value + peb
        weight = torch.softmax(self.weight_encoding(relation), dim=2)
        weight = weight * mask[..., None]  # (B, M, k, g)
        b, m, k, c = value.shape
        value = value.reshape(b, m, k, self.groups, c // self.groups)
        out = torch.einsum("bmkgi,bmkg->bmgi", value, weight)
        return out.reshape(b, m, c)


class Block(nn.Module):
    """One PTv2 block: linear, attention, linear, residual."""

    def __init__(self, channels: int, groups: int) -> None:
        super().__init__()
        self.attn = GroupedVectorAttention(channels, groups)
        self.fc1 = nn.Linear(channels, channels, bias=False)
        self.fc3 = nn.Linear(channels, channels, bias=False)
        self.norm1 = PointBatchNorm(channels)
        self.norm2 = PointBatchNorm(channels)
        self.norm3 = PointBatchNorm(channels)
        self.act = nn.ReLU()

    def forward(self, points: Points, idx: Tensor, mask: Tensor) -> Points:
        """Residual block on the features."""
        identity = points.feat
        feat = self.act(self.norm1(self.fc1(points.feat)))
        feat = self.attn(feat, points.coord, idx, mask)
        feat = self.act(self.norm2(feat))
        feat = self.norm3(self.fc3(feat))
        return Points(points.coord, self.act(identity + feat), points.valid)


class BlockSequence(nn.Module):
    """Blocks sharing one kNN graph."""

    def __init__(
        self, depth: int, channels: int, groups: int, neighbours: int
    ) -> None:
        super().__init__()
        self.neighbours = neighbours
        self.blocks = nn.ModuleList(
            [Block(channels, groups) for _ in range(depth)]
        )

    def forward(self, points: Points) -> Points:
        """Run every block."""
        idx, mask = knn(points.coord, points.valid, self.neighbours)
        for block in self.blocks:
            points = block(points, idx, mask)
        return points


def voxel_keys(coord: Tensor, valid: Tensor, grid: float) -> Tensor:
    """One int64 key per point naming its voxel; invalid rows get a
    sentinel. Voxels start at the per-sample minimum, as in the original."""
    start = coord.masked_fill(~valid[..., None], float("inf")).amin(1)
    cell = torch.floor((coord - start[:, None]) / grid).long()
    key = (cell[..., 0] << _VOXEL_BITS | cell[..., 1]) << _VOXEL_BITS
    key = key | cell[..., 2]
    return key.masked_fill(~valid, _INVALID_KEY)


class GridPool(nn.Module):
    """Grid pooling: max of the features, mean of the coordinates, per
    occupied voxel, padded to ``cap`` slots per sample."""

    def __init__(
        self, in_channels: int, out_channels: int, grid_size: float
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.fc = nn.Linear(in_channels, out_channels, bias=False)
        self.norm = PointBatchNorm(out_channels)
        self.act = nn.ReLU()

    def forward(
        self, points: Points, cap: int
    ) -> tuple[Points, Tensor, Tensor]:
        """Pooled points, the slot of every input point (B, M) and the
        number of occupied voxels per sample (B,) for overflow checks."""
        coord, feat, valid = points
        feat = self.act(self.norm(self.fc(feat)))
        b, m, c = feat.shape
        key = voxel_keys(coord, valid, self.grid_size)
        key, order = key.sort(dim=1)
        sorted_valid = valid.gather(1, order)
        first = torch.ones_like(sorted_valid)
        first[:, 1:] = key[:, 1:] != key[:, :-1]
        first = first & sorted_valid
        slot = first.long().cumsum(1) - 1
        n_voxels = first.sum(1)
        slot = slot.clamp(max=cap - 1).masked_fill(~sorted_valid, cap)
        cluster = torch.empty_like(slot).scatter_(1, order, slot)
        # one spare slot (index cap) swallows the padded rows
        pooled = feat.new_zeros(b, cap + 1, c).scatter_reduce(
            1, cluster[..., None].expand(-1, -1, c), feat, "amax",
            include_self=False,
        )  # fmt: skip
        csum = coord.new_zeros(b, cap + 1, 3).scatter_add(
            1, cluster[..., None].expand(-1, -1, 3), coord
        )
        count = coord.new_zeros(b, cap + 1).scatter_add(
            1, cluster, torch.ones_like(cluster, dtype=coord.dtype)
        )
        pcoord = csum[:, :cap] / count[:, :cap, None].clamp(min=1)
        pvalid = (
            torch.arange(cap, device=coord.device)[None] < n_voxels[:, None]
        )
        cluster = cluster.clamp(max=cap - 1)
        return Points(pcoord, pooled[:, :cap], pvalid), cluster, n_voxels


class UnpoolWithSkip(nn.Module):
    """Map every fine point back to its voxel's feature, plus the skip."""

    def __init__(
        self, in_channels: int, skip_channels: int, out_channels: int
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            PointBatchNorm(out_channels),
            nn.ReLU(),
        )
        self.proj_skip = nn.Sequential(
            nn.Linear(skip_channels, out_channels),
            PointBatchNorm(out_channels),
            nn.ReLU(),
        )

    def forward(self, points: Points, skip: Points, cluster: Tensor) -> Points:
        """Unpool ``points`` onto the rows of ``skip``."""
        feat = self.proj(points.feat)
        c = feat.shape[-1]
        feat = feat.gather(1, cluster[..., None].expand(-1, -1, c))
        return Points(skip.coord, feat + self.proj_skip(skip.feat), skip.valid)


class Encoder(nn.Module):
    """Grid pool then blocks."""

    def __init__(
        self,
        depth: int,
        in_channels: int,
        channels: int,
        groups: int,
        grid_size: float,
    ) -> None:
        super().__init__()
        self.down = GridPool(in_channels, channels, grid_size)
        self.blocks = BlockSequence(depth, channels, groups, NEIGHBOURS)

    def forward(
        self, points: Points, cap: int
    ) -> tuple[Points, Tensor, Tensor]:
        """Pooled and refined points, cluster map, voxel counts."""
        points, cluster, n_voxels = self.down(points, cap)
        refined: Points = self.blocks(points)
        return refined, cluster, n_voxels


class Decoder(nn.Module):
    """Unpool then blocks."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        channels: int,
        groups: int,
    ) -> None:
        super().__init__()
        self.up = UnpoolWithSkip(in_channels, skip_channels, channels)
        self.blocks = BlockSequence(1, channels, groups, NEIGHBOURS)

    def forward(self, points: Points, skip: Points, cluster: Tensor) -> Points:
        """Refined fine points."""
        refined: Points = self.blocks(self.up(points, skip, cluster))
        return refined


class PatchEmbed(nn.Module):
    """Input projection and the first attention blocks."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(3, PATCH_CHANNELS, bias=False),
            PointBatchNorm(PATCH_CHANNELS),
            nn.ReLU(),
        )
        self.blocks = BlockSequence(
            1, PATCH_CHANNELS, PATCH_GROUPS, PATCH_NEIGHBOURS
        )

    def forward(self, points: Points) -> Points:
        """Embedded points."""
        feat: Tensor = self.proj(points.feat)
        out: Points = self.blocks(Points(points.coord, feat, points.valid))
        return out


class PointTransformerV2(nn.Module):
    """Four-stage U-shaped PTv2 returning per-point class logits and
    features (B, N, 48)."""

    def __init__(self, caps: tuple[int, ...] = DEFAULT_CAPS) -> None:
        super().__init__()
        if len(caps) != len(ENC_DEPTHS):
            msg = f"need {len(ENC_DEPTHS)} stage capacities, got {caps}"
            raise ValueError(msg)
        if min(caps) < NEIGHBOURS:
            msg = f"stage capacity below the {NEIGHBOURS} neighbours: {caps}"
            raise ValueError(msg)
        self.caps = tuple(caps)
        self.patch_embed = PatchEmbed()
        enc_channels = (PATCH_CHANNELS, *ENC_CHANNELS)
        dec_channels = (*DEC_CHANNELS, ENC_CHANNELS[-1])
        self.enc_stages = nn.ModuleList(
            [
                Encoder(
                    ENC_DEPTHS[i],
                    enc_channels[i],
                    enc_channels[i + 1],
                    ENC_GROUPS[i],
                    GRID_SIZES[i],
                )
                for i in range(len(ENC_DEPTHS))
            ]
        )
        self.dec_stages = nn.ModuleList(
            [
                Decoder(
                    dec_channels[i + 1],
                    enc_channels[i],
                    dec_channels[i],
                    DEC_GROUPS[i],
                )
                for i in range(len(ENC_DEPTHS))
            ]
        )
        self.seg_head = nn.Sequential(
            nn.Linear(DEC_CHANNELS[0], DEC_CHANNELS[0]),
            PointBatchNorm(DEC_CHANNELS[0]),
            nn.ReLU(),
            nn.Linear(DEC_CHANNELS[0], NUM_CLASSES),
        )
        self.overflow = 0  # samples whose voxels exceeded a capacity

    def forward(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """Logits (B, N, 16) and features (B, N, 48) of xyz (B, N, 3)."""
        valid = torch.ones(xyz.shape[:2], dtype=torch.bool, device=xyz.device)
        points = self.patch_embed(Points(xyz, xyz, valid))
        skips: list[tuple[Points, Tensor]] = []
        overflow = xyz.new_zeros((), dtype=torch.long)
        for stage, cap in zip(self.enc_stages, self.caps, strict=True):
            pooled, cluster, n_voxels = stage(points, cap)
            overflow = overflow + (n_voxels > cap).sum()
            skips.append((points, cluster))
            points = pooled
        for stage in reversed(self.dec_stages):
            skip, cluster = skips.pop()
            points = stage(points, skip, cluster)
        self._overflow = overflow  # read it after a sync, never inside
        seg: Tensor = self.seg_head(points.feat)
        return seg, points.feat

    def overflow_count(self) -> int:
        """Samples of the last forward that exceeded a stage capacity."""
        return int(self._overflow.item()) if hasattr(self, "_overflow") else 0
