"""LiDAR-HMR end to end: person points -> SMPL mesh, pose and shape.

Pure-PyTorch port of the inference path of LiDAR-HMR (Fan et al.,
``third_party/LiDAR-HMR``) built from the bundle that
``lidar_bedlam/scripts/baselines/export_lidar_hmr.py`` writes from the
release weights. Input is one person's returns in the model's frame:
z up, centred on the box centre, exactly ``n_points`` rows (random
subset or repeats). Output vertices are in the same frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from lidar_bedlam.models.lidar_hmr.graphormer import MeshCascade
from lidar_bedlam.models.lidar_hmr.meshik import MeshIK, axis_angle_theta
from lidar_bedlam.models.lidar_hmr.prn import Prn
from lidar_bedlam.models.lidar_hmr.ptv2 import DEFAULT_CAPS

#: the recipe the release weights were trained with
TRAIN_POINTS = 1024
#: padded voxel capacities per input size, from Waymo person clouds
CAPS_BY_POINTS: dict[int, tuple[int, ...]] = {
    1024: DEFAULT_CAPS,
    512: (384, 160, 64, 16),
    256: (256, 128, 48, 16),
}


class MeshNet(nn.Module):
    """PRN followed by the mesh cascade (``pmg`` in the original)."""

    def __init__(
        self,
        adj: list[Tensor],
        par_index: list[Tensor],
        first_child: list[Tensor],
        caps: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.pct_pose = Prn(caps)
        self.cascade = MeshCascade(adj, par_index, first_child)

    def forward(self, xyz: Tensor) -> dict[str, Tensor]:
        """Free vertices and vertex features plus the PRN outputs."""
        out: dict[str, Tensor] = self.pct_pose(xyz)
        mesh, vert_feat = self.cascade(out["pose"], out["feat"])
        out["mesh_out"] = mesh
        out["vert_feat"] = vert_feat
        return out


class LidarHmr(nn.Module):
    """The full model; ``forward`` returns the original's output names."""

    def __init__(
        self,
        adj: list[Tensor],
        par_index: list[Tensor],
        first_child: list[Tensor],
        smpl: dict[str, Tensor],
        indx_vert: list[Tensor],
        caps: tuple[int, ...] = DEFAULT_CAPS,
    ) -> None:
        super().__init__()
        self.pmg = MeshNet(adj, par_index, first_child, caps)
        self.beta_regressor = nn.Sequential(
            nn.Linear(23 * 3 + 48 * 2, 96),
            nn.Linear(96, 24),
            nn.Linear(24, 10),
        )
        self.smpl = MeshIK(smpl, indx_vert)

    def forward(self, xyz: Tensor) -> dict[str, Tensor]:
        """``mesh_refine`` (B, 6890, 3), ``pose_theta`` (B, 72),
        ``pose_beta`` (B, 10), ``trans`` (B, 3) and the intermediates."""
        out: dict[str, Tensor] = self.pmg(xyz)
        # the IK (SVD per joint) has no half-precision kernels: leave any
        # autocast region here and continue in float32
        with torch.autocast(xyz.device.type, enabled=False):
            mesh = out["mesh_out"].float()
            vert_feat = out["vert_feat"].float()
            bones = self.smpl.bone_lengths(mesh)
            template = self.smpl.template_bones[None].expand_as(bones)
            feats = torch.cat(
                [
                    bones,
                    template,
                    bones - template,
                    vert_feat.mean(1),
                    vert_feat.amax(1),
                ],
                dim=-1,
            )
            betas = self.beta_regressor(feats)
            verts, rot_mats, trans = self.smpl(betas, mesh)
        out.update(
            {
                "mesh_refine": verts,
                "rot_mats": rot_mats,
                "pose_theta": axis_angle_theta(rot_mats),
                "pose_beta": betas,
                "trans": trans,
            }
        )
        return out


def _rename(key: str) -> str:
    """Original state-dict key -> this module tree."""
    for old, new in (
        ("pmg.fc.", "pmg.cascade.fc."),
        ("pmg.location_decoder.", "pmg.cascade.location_decoder."),
        ("pmg.nl1.", "pmg.cascade.nl1."),
        ("pmg.nl2.", "pmg.cascade.nl2."),
        ("pmg.p2m_.", "pmg.cascade.p2m_."),
        ("pmg.mesh_layer.", "pmg.cascade.mesh_layer."),
        ("pmg.up1.", "pmg.cascade.up1."),
        ("pmg.up2.", "pmg.cascade.up2."),
    ):
        if key.startswith(old):
            return new + key[len(old) :]
    return key


def load_bundle(
    path: Path, device: torch.device | str = "cpu"
) -> dict[str, Any]:
    """The exported bundle (weights, graph constants, references)."""
    bundle: dict[str, Any] = torch.load(
        path, map_location=device, weights_only=False
    )
    return bundle


def build_lidar_hmr(
    bundle: dict[str, Any],
    n_points: int = TRAIN_POINTS,
    caps: tuple[int, ...] | None = None,
) -> LidarHmr:
    """The model with the release weights, in eval mode on the CPU."""
    if caps is None:
        if n_points not in CAPS_BY_POINTS:
            msg = f"no default capacities for {n_points} points; pass caps"
            raise ValueError(msg)
        caps = CAPS_BY_POINTS[n_points]
    model = LidarHmr(
        bundle["adj"],
        bundle["par_index"],
        bundle["first_child"],
        bundle["smpl"],
        bundle["indx_vert"],
        caps,
    )
    state = {_rename(k): v for k, v in bundle["state"].items()}
    model.load_state_dict(state, strict=True)
    return model.eval()


def load_lidar_hmr(
    path: Path,
    n_points: int = TRAIN_POINTS,
    device: torch.device | str = "cuda",
    caps: tuple[int, ...] | None = None,
) -> LidarHmr:
    """Load the bundle at ``path`` and build the model on ``device``."""
    model = build_lidar_hmr(load_bundle(path), n_points, caps)
    return model.to(device)
