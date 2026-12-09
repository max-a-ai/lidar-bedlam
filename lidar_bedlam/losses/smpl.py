"""Training losses on batches produced by :mod:`data.torch_dataset`.

All functions take a prediction dict and the batch dict, respect the
``has_*`` / ``*_valid`` flags, and return per-batch scalars. Everything
is in the crop camera frame (metres, crop pixels).

Prediction keys (all float tensors, batch first):
``global_orient`` (B, 3, 3) or (B, 3), ``body_pose`` (B, 23, 3, 3) or
(B, 69), ``betas`` (B, 10), ``transl`` (B, 3), ``joints3d`` (B, J, 3),
``kp2d`` (B, J, 2), ``box3d`` (B, 7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor

from lidar_bedlam.data.schema import JOINT_CONVENTIONS, WAYMO15_TO_COCO17
from lidar_bedlam.losses.pose_prior import PosePrior

# Waymo pedestrian boxes are padded (about 0.90 x 1.78 x 1.00 m) while the
# box we derive from the mesh extent is about 0.61 x 1.68 x 0.59 m, so the
# size term asked for 28 cm more length and 40 cm more width on every Waymo
# row. The keypoints pin shoulders, elbows and wrists, so the only free way
# to widen the extent was to rotate the wrists and hands outward: 31-39 deg
# of wrist bend that no label supervises. Centre and heading share no such
# convention mismatch and stay on.
WAYMO_CONVENTION_ID = JOINT_CONVENTIONS.index("waymo15")


def rodrigues(aa: Tensor) -> Tensor:
    """Axis-angle (..., 3) to rotation matrices (..., 3, 3)."""
    angle = torch.linalg.norm(aa, dim=-1, keepdim=True).clamp_min(1e-8)
    axis = aa / angle
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(
        *aa.shape[:-1], 3, 3
    )
    eye = torch.eye(3, dtype=aa.dtype, device=aa.device)
    sin = torch.sin(angle)[..., None]
    cos = torch.cos(angle)[..., None]
    return eye + sin * k + (1 - cos) * (k @ k)


def as_rotmats(x: Tensor, n_joints: int) -> Tensor:
    """Accept axis-angle or rotation matrices; return (B, n_joints, 3, 3)."""
    if x.shape[-1] == 3 and x.dim() >= 3 and x.shape[-2] == 3:
        return x.reshape(x.shape[0], n_joints, 3, 3)
    return rodrigues(x.reshape(x.shape[0], n_joints, 3))


def token_manifold_distance(tokenizer: Any, rotmats: Tensor) -> Tensor:
    """Per-row squared 6-D distance between the 21 body rotations and their
    round trip through the frozen tokenizer (encode, nearest code, decode).

    The target is detached: the gradient pulls the prediction toward the
    nearest codebook pose, never the other way."""
    from lidar_bedlam.body.pose_tokenizer import matrix_to_rot6d_rows

    body = rotmats[:, :21].float()
    with torch.no_grad():
        q, _ = tokenizer.quantize(tokenizer.encode(body))
        target = tokenizer.decode(q)
    d = (matrix_to_rot6d_rows(body) - matrix_to_rot6d_rows(target)) ** 2
    out: Tensor = d.reshape(d.shape[0], -1).mean(1)
    return out


def _masked_mean(err: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``err`` over the entries where ``mask`` is True (or 0)."""
    m = mask.to(err.dtype)
    denom = m.sum().clamp_min(1.0)
    return (err * m).sum() / denom


def label_weight(batch: dict[str, Tensor]) -> Tensor:
    """Per-record weight of the mesh label: 1 for a real label, the
    fitter's confidence for a pseudo-GT label, 0 without a label."""
    has = batch["has_smpl"].float()
    conf = batch.get("label_conf")
    return has if conf is None else has * conf.float()


def smpl_param_loss(
    pred: dict[str, Tensor], batch: dict[str, Tensor]
) -> dict[str, Tensor]:
    """MSE on rotation matrices (orient, body pose) and on betas."""
    has = label_weight(batch)
    go_p = as_rotmats(pred["global_orient"], 1)
    go_g = as_rotmats(batch["global_orient"], 1)
    bp_p = as_rotmats(pred["body_pose"], 23)
    bp_g = as_rotmats(batch["body_pose"], 23)
    per_sample_go = ((go_p - go_g) ** 2).flatten(1).mean(1)
    per_sample_bp = ((bp_p - bp_g) ** 2).flatten(1).mean(1)
    per_sample_betas = ((pred["betas"] - batch["betas"]) ** 2).mean(1)
    return {
        "global_orient": _masked_mean(per_sample_go, has),
        "body_pose": _masked_mean(per_sample_bp, has),
        "betas": _masked_mean(per_sample_betas, has),
    }


_WAYMO_SEL = torch.from_numpy(np.nonzero(WAYMO15_TO_COCO17 >= 0)[0])
_COCO_SEL = torch.from_numpy(WAYMO15_TO_COCO17[WAYMO15_TO_COCO17 >= 0])


def _by_convention(
    pred_smpl: Tensor,
    pred_coco: Tensor | None,
    gt: Tensor,
    valid: Tensor,
    conv: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Per-sample error rows and masks, comparing SMPL-24 rows to the SMPL
    joints and waymo15 rows to the COCO joints regressed from the mesh."""
    n = pred_smpl.shape[1]
    err = (pred_smpl - gt[:, :n]).abs().sum(-1)
    mask = valid[:, :n].clone()
    if conv is None or pred_coco is None:
        return err, mask
    waymo = conv == 1
    if not bool(waymo.any()):
        return err, mask
    wsel = _WAYMO_SEL.to(gt.device)
    csel = _COCO_SEL.to(gt.device)
    err_w = (pred_coco[:, csel] - gt[:, wsel]).abs().sum(-1)
    mask_w = valid[:, wsel] & waymo[:, None]
    mask = mask & ~waymo[:, None]
    return torch.cat([err, err_w], 1), torch.cat([mask, mask_w], 1)


def camera_row_scale(batch: dict[str, Tensor]) -> Tensor:
    """Divisor (B,) for metric errors: the label depth (at least 1 m) of
    rows without points, 1 elsewhere. A camera-only row at 25 m then costs
    the same relative error as one at 8 m instead of three times the
    metres. Identity when the batch carries no ``has_points``."""
    z = batch["transl"][:, 2].abs().clamp_min(1.0)
    has_pts = batch.get("has_points")
    if has_pts is None:
        return torch.ones_like(z)
    return torch.where(has_pts.bool(), torch.ones_like(z), z)


def joints3d_loss(
    pred: dict[str, Tensor], batch: dict[str, Tensor], relative: bool = False
) -> Tensor:
    """L1 on 3D joints in the camera frame, convention aware."""
    err, mask = _by_convention(
        pred["joints3d"],
        pred.get("joints_coco"),
        batch["joints3d"],
        batch["joints3d_valid"],
        batch.get("joint_convention_id"),
    )
    if relative:
        err = err / camera_row_scale(batch)[:, None]
    return _masked_mean(err, mask)


def kp2d_loss(
    pred: dict[str, Tensor], batch: dict[str, Tensor], crop_size: int
) -> Tensor:
    """L1 on 2D keypoints in crop units, over confident keypoints."""
    gt = batch["kp2d"]
    conf = (gt[..., 2] > 0) & batch["has_kp2d"][:, None]
    err, mask = _by_convention(
        pred["kp2d"],
        pred.get("kp2d_coco"),
        gt[..., :2],
        conf,
        batch.get("joint_convention_id"),
    )
    err = err / crop_size
    return _masked_mean(err, mask) if mask.any() else err.sum() * 0


def translation_loss(
    pred: Tensor, batch: dict[str, Tensor], relative: bool = False
) -> Tensor:
    """L1 on the SMPL translation (3D placement) in the camera frame."""
    err = (pred - batch["transl"]).abs().sum(-1)
    if relative:
        err = err / camera_row_scale(batch)
    return _masked_mean(err, label_weight(batch))


def select_box(pred: dict[str, Tensor], batch: dict[str, Tensor]) -> Tensor:
    """The predicted box a row is scored on: the padded-convention box on
    Waymo rows (see :data:`WAYMO_CONVENTION_ID`) when the model has one,
    the mesh-extent box everywhere else."""
    box = pred["box3d"]
    padded = pred.get("box3d_padded")
    conv = batch.get("joint_convention_id")
    if padded is None or conv is None:
        return box
    waymo = conv.reshape(-1, 1) == WAYMO_CONVENTION_ID
    return torch.where(waymo, padded, box)


GROUND_TOLERANCE_M = 0.05  # box labels are padded by about this much


def mesh_bottom(vertices: Tensor) -> Tensor:
    """Lowest point of each mesh (B,) in the camera frame (y points down,
    so the bottom is the largest y)."""
    return vertices[..., 1].amax(1)


def shape_prior_loss(betas: Tensor, batch: dict[str, Tensor]) -> Tensor:
    """Mean squared beta over the rows without a mesh label; SMPL betas are
    unit-variance shape coefficients, so this is a standard Gaussian prior."""
    per_sample = (betas.float() ** 2).mean(1)
    return _masked_mean(per_sample, ~batch["has_smpl"].bool())


def ground_box_loss(
    vertices: Tensor, batch: dict[str, Tensor], tol: float = GROUND_TOLERANCE_M
) -> Tensor:
    """The mesh bottom sits at the labelled box bottom, the ground under
    the feet: L1 in metres beyond ``tol`` on rows with a 3D box."""
    gt = batch["box3d"]
    gt_bottom = gt[:, 1] + gt[:, 4] / 2
    err = ((mesh_bottom(vertices) - gt_bottom).abs() - tol).clamp_min(0.0)
    return _masked_mean(err, batch["has_box3d"])


def ground_lidar_loss(
    vertices: Tensor,
    batch: dict[str, Tensor],
    margin: float = GROUND_TOLERANCE_M,
) -> Tensor:
    """Label-free: the mesh bottom may not be above the lowest LiDAR return
    on the person (a beam can hit the shin, never below the sole). Hinge in
    metres beyond ``margin`` on rows with valid points."""
    pts_y = batch["points"][..., 1].float()
    valid = batch["points_valid"].bool()
    lowest = torch.where(valid, pts_y, torch.full_like(pts_y, -1e9)).amax(1)
    floating = (lowest - mesh_bottom(vertices) - margin).clamp_min(0.0)
    return _masked_mean(floating, valid.any(1))


def box3d_loss(
    pred: Tensor, batch: dict[str, Tensor], relative: bool = False
) -> Tensor:
    """Centre L1 + size L1 + heading (1 - cos) on the 7-vector 3D box."""
    gt = batch["box3d"]
    centre = (pred[:, :3] - gt[:, :3]).abs().sum(-1)
    if relative:
        centre = centre / camera_row_scale(batch)
    size = (pred[:, 3:6] - gt[:, 3:6]).abs().sum(-1)
    yaw = 1.0 - torch.cos(pred[:, 6] - gt[:, 6])
    return _masked_mean(centre + size + yaw, batch["has_box3d"])


def box_conf_loss(
    pred_conf: Tensor, pred_box: Tensor, batch: dict[str, Tensor]
) -> Tensor:
    """L1 between the predicted confidence and the true 3D IoU (no grad)."""
    from lidar_bedlam.geometry.boxes import iou3d
    from lidar_bedlam.geometry.camera import CAMERA_UP_AXIS

    pb = pred_box.detach().cpu().double().numpy()
    gb = batch["box3d"].detach().cpu().double().numpy()
    target = torch.tensor(
        [iou3d(a, b, CAMERA_UP_AXIS) for a, b in zip(pb, gb, strict=True)],
        dtype=pred_conf.dtype,
        device=pred_conf.device,
    )
    return _masked_mean((pred_conf - target).abs(), batch["has_box3d"])


@dataclass
class LossWeights:
    """Relative weights of the loss terms."""

    global_orient: float = 1.0
    body_pose: float = 1.0
    betas: float = 0.005
    joints3d: float = 5.0
    kp2d: float = 1.0
    transl: float = 5.0
    box3d: float = 1.0
    box_conf: float = 1.0
    lidar_chamfer: float = 0.0
    lidar_icp: float = 0.0
    vertex: float = 0.0
    normal: float = 0.0
    edge: float = 0.0
    pose_prior: float = 0.0  # unobserved joints of unlabelled-mesh rows
    # zero-mean unit Gaussian on the betas of rows without a mesh label:
    # keypoint-only rows leave the shape free and it drifts (|beta| 12-17
    # on Waymo after 80k steps, real bodies near 3)
    shape_prior: float = 0.0
    # distance of the predicted body pose to its round trip through the
    # frozen TokenHMR tokenizer (rows without a mesh label): a data-driven
    # plausibility prior on the pose manifold
    token_prior: float = 0.0
    # VQ commitment of the token pose head (only emitted by that head)
    token_commit: float = 0.25
    # rows without points (modality dropout): placement errors divided by
    # the label depth, so far camera-only rows do not dominate the batch
    transl_relative_no_points: bool = True
    # feet on the ground: mesh bottom at the labelled box bottom, and never
    # above the lowest LiDAR return (losses.smpl.ground_*_loss)
    ground_box: float = 0.0
    ground_lidar: float = 0.0
    crop_size: int = 256
    extra: dict[str, float] = field(default_factory=dict)


class FusionLoss:
    """Weighted sum of all terms; returns the total and the parts.

    ``smpl`` (an smplx layer) and ``faces`` enable the mesh terms: the
    labelled mesh is built from the record's parameters on the fly.
    """

    def __init__(
        self,
        weights: LossWeights | None = None,
        smpl: Any = None,
        faces: Tensor | None = None,
        prior: PosePrior | None = None,
        tokenizer: Any = None,
    ) -> None:
        self.w = weights or LossWeights()
        self.smpl = smpl
        self.faces = faces
        self.prior = prior
        self.tokenizer = tokenizer  # body.pose_tokenizer.PoseTokenizer

    def __call__(
        self, pred: dict[str, Tensor], batch: dict[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        rel = self.w.transl_relative_no_points
        parts = smpl_param_loss(pred, batch)
        parts["joints3d"] = joints3d_loss(pred, batch, relative=rel)
        parts["transl"] = translation_loss(pred["transl"], batch, relative=rel)
        box = select_box(pred, batch)
        parts["box3d"] = box3d_loss(box, batch, relative=rel)
        if "kp2d" in pred:
            parts["kp2d"] = kp2d_loss(pred, batch, self.w.crop_size)
        if "box_conf" in pred and "box3d" in pred:
            parts["box_conf"] = box_conf_loss(pred["box_conf"], box, batch)
        if "vertices" in pred and self.w.ground_box > 0:
            parts["ground_box"] = ground_box_loss(pred["vertices"], batch)
        if "vertices" in pred and self.w.ground_lidar > 0:
            parts["ground_lidar"] = ground_lidar_loss(pred["vertices"], batch)
        parts.update(self._surface_terms(pred, batch))
        parts.update(self._mesh_terms(pred, batch))
        if self.prior is not None and self.w.pose_prior > 0:
            # rows with a full SMPL label are covered by the rotation loss
            energy = self.prior(as_rotmats(pred["body_pose"], 23))
            parts["pose_prior"] = _masked_mean(
                energy, ~batch["has_smpl"].bool()
            )
        if self.w.shape_prior > 0:
            parts["shape_prior"] = shape_prior_loss(pred["betas"], batch)
        if self.tokenizer is not None and self.w.token_prior > 0:
            parts["token_prior"] = _masked_mean(
                token_manifold_distance(
                    self.tokenizer, as_rotmats(pred["body_pose"], 23)
                ),
                ~batch["has_smpl"].bool(),
            )
        if "token_commit" in pred:
            parts["token_commit"] = pred["token_commit"]
        total = torch.zeros(
            (), dtype=pred["betas"].dtype, device=pred["betas"].device
        )
        for name, value in parts.items():
            total = total + getattr(self.w, name) * value
        return total, parts

    def _surface_terms(
        self, pred: dict[str, Tensor], batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if (
            self.faces is None
            or "vertices" not in pred
            or "points" not in batch
        ):
            return {}
        if self.w.lidar_chamfer <= 0 and self.w.lidar_icp <= 0:
            return {}
        from lidar_bedlam.losses.lidar_surface import chamfer_loss, icp_loss

        verts = pred["vertices"].float()
        faces = self.faces.to(verts.device)
        points = batch["points"].float()
        valid = batch["points_valid"].bool()
        origin = batch.get("sensor_origin")
        if origin is None:
            origin = torch.zeros(len(verts), 3, device=verts.device)
        out: dict[str, Tensor] = {}
        if self.w.lidar_chamfer > 0:
            offset = pred.get(
                "clothing_offset", torch.zeros((), device=verts.device)
            )
            out["lidar_chamfer"] = chamfer_loss(
                verts, faces, origin.float(), points, valid, offset.float()
            )
        if self.w.lidar_icp > 0:
            out["lidar_icp"] = icp_loss(
                verts, faces, origin.float(), points, valid
            )
        return out

    def _mesh_terms(
        self, pred: dict[str, Tensor], batch: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        if self.smpl is None or self.faces is None or "vertices" not in pred:
            return {}
        if self.w.vertex <= 0 and self.w.normal <= 0 and self.w.edge <= 0:
            return {}
        from lidar_bedlam.losses.mesh import (
            edge_loss,
            normal_loss,
            vertex_loss,
        )

        has = label_weight(batch)
        if not (has > 0).any():
            zero = pred["vertices"].sum() * 0.0
            return {"vertex": zero, "normal": zero, "edge": zero}
        with torch.no_grad():
            gt = self.smpl(
                betas=batch["betas"].float(),
                global_orient=batch["global_orient"].float(),
                body_pose=batch["body_pose"].float(),
                transl=batch["transl"].float(),
            )
        gt_v = gt.vertices.float()
        gt_root = gt.joints[:, 0].float()
        pv = pred["vertices"].float()
        root = pred["joints3d"][:, 0].float()
        faces = self.faces.to(pv.device)
        out: dict[str, Tensor] = {}
        if self.w.vertex > 0:
            out["vertex"] = _masked_mean(
                vertex_loss(pv, gt_v, root, gt_root), has
            )
        if self.w.normal > 0:
            out["normal"] = _masked_mean(normal_loss(pv, gt_v, faces), has)
        if self.w.edge > 0:
            out["edge"] = _masked_mean(edge_loss(pv, gt_v, faces), has)
        return out
