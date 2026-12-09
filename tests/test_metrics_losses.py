"""Metrics and losses behave on synthetic data."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from lidar_bedlam.losses.smpl import FusionLoss, as_rotmats, rodrigues
from lidar_bedlam.metrics.detection import (
    average_precision,
    box_detection_metrics,
    error_by_distance,
    translation_error,
)
from lidar_bedlam.metrics.pose import mpjpe, pa_mpjpe, procrustes_align


def test_mpjpe_and_pa_mpjpe() -> None:
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(24, 3))
    pred = gt + 0.01
    assert np.isclose(mpjpe(pred, gt), np.sqrt(3) * 10.0)
    rot = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    moved = 1.3 * gt @ rot.T + [1.0, 2.0, 3.0]
    assert pa_mpjpe(moved, gt) < 1e-6
    valid = np.ones(24, bool)
    valid[:4] = False
    assert np.allclose(procrustes_align(moved, gt, valid), gt)


def test_translation_error_and_bins() -> None:
    e = translation_error(
        np.zeros((3, 3)), np.array([[3, 4, 0], [0, 0, 1], [0, 0, 0]])
    )
    assert np.allclose(e, [5.0, 1.0, 0.0])
    bins = error_by_distance(
        e, np.array([5.0, 15.0, 25.0]), (0.0, 10.0, 20.0, np.inf)
    )
    assert bins == {"0-10m": 5.0, "10-20m": 1.0, ">20m": 0.0}


def test_average_precision() -> None:
    assert np.isclose(
        average_precision(np.array([True, True]), np.ones(2)), 1.0
    )
    # best-ranked wrong, then right: recall 0.5 at precision 0.5
    ap = average_precision(np.array([False, True]), np.array([0.9, 0.1]))
    assert np.isclose(ap, 0.25)


def test_box_detection_metrics_perfect() -> None:
    boxes = np.array(
        [[0, 0, 5, 0.6, 1.7, 0.4, 0.2], [1, 0, 9, 0.6, 1.7, 0.4, -1.0]]
    )
    res = box_detection_metrics(boxes, boxes)
    assert np.isclose(res.map, 1.0) and np.isclose(res.mean_iou, 1.0)


def test_rodrigues_matches_scipy() -> None:
    from lidar_bedlam.geometry.rotations import axis_angle_to_matrix

    aa = np.array([[0.2, -0.5, 1.1], [0.0, 0.0, 0.0]])
    r = rodrigues(torch.tensor(aa)).numpy()
    assert np.allclose(r, axis_angle_to_matrix(aa), atol=1e-6)


def _batch(b: int = 2) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "has_smpl": torch.tensor([True, False]),
        "global_orient": torch.randn(b, 3, generator=g),
        "body_pose": torch.randn(b, 69, generator=g) * 0.3,
        "betas": torch.randn(b, 10, generator=g),
        "transl": torch.randn(b, 3, generator=g),
        "joints3d": torch.randn(b, 24, 3, generator=g),
        "joints3d_valid": torch.ones(b, 24, dtype=torch.bool),
        "kp2d": torch.rand(b, 24, 3, generator=g) * 256,
        "has_kp2d": torch.tensor([True, True]),
        "box3d": torch.randn(b, 7, generator=g),
        "has_box3d": torch.tensor([True, True]),
    }


def test_fusion_loss_zero_on_ground_truth() -> None:
    batch = _batch()
    pred = {
        "global_orient": batch["global_orient"],
        "body_pose": batch["body_pose"],
        "betas": batch["betas"],
        "transl": batch["transl"],
        "joints3d": batch["joints3d"],
        "kp2d": batch["kp2d"][..., :2],
        "box3d": batch["box3d"],
    }
    total, parts = FusionLoss()(pred, batch)
    assert total.item() < 1e-6 and all(v.item() < 1e-6 for v in parts.values())


def test_fusion_loss_respects_flags() -> None:
    batch = _batch()
    pred = {
        "global_orient": torch.zeros(2, 3),
        "body_pose": torch.zeros(2, 69),
        "betas": batch["betas"] + 1.0,
        "transl": batch["transl"] + 1.0,
        "joints3d": batch["joints3d"],
        "box3d": batch["box3d"],
    }
    _, parts = FusionLoss()(pred, batch)
    # only sample 0 has SMPL, so betas error is exactly 1 (MSE of +1)
    assert np.isclose(parts["betas"].item(), 1.0)
    assert np.isclose(parts["transl"].item(), 3.0)
    assert "kp2d" not in parts


def test_joint_losses_use_coco_joints_for_waymo_rows() -> None:
    from lidar_bedlam.data.schema import WAYMO15_TO_COCO17

    batch = _batch()
    coco = torch.randn(2, 17, 3)
    sel = WAYMO15_TO_COCO17 >= 0
    # sample 1 carries Waymo keypoints: rows in waymo15 order
    batch["joints3d"] = batch["joints3d"].clone()
    batch["joints3d"][1, :15] = 0.0
    batch["joints3d"][1, : int(sel.sum())] = coco[1, WAYMO15_TO_COCO17[sel]]
    batch["joints3d_valid"] = batch["joints3d_valid"].clone()
    batch["joints3d_valid"][1] = False
    batch["joints3d_valid"][1, : int(sel.sum())] = True
    batch["joint_convention_id"] = torch.tensor([0, 1])
    pred = {
        "global_orient": batch["global_orient"],
        "body_pose": batch["body_pose"],
        "betas": batch["betas"],
        "transl": batch["transl"],
        "joints3d": batch["joints3d"] + 5.0,  # SMPL joints wrong on purpose
        "joints_coco": coco,
        "box3d": batch["box3d"],
    }
    _, parts = FusionLoss()(pred, batch)
    # sample 0 (smpl24): error 15 on each valid joint; sample 1 (waymo15):
    # 0 on its 13 shared COCO joints; the loss is the mean over all of them
    n0 = int(batch["joints3d_valid"][0].sum())
    n1 = int(sel.sum())
    expected = 15.0 * n0 / (n0 + n1)
    assert np.isclose(parts["joints3d"].item(), expected, atol=1e-4)
    pred["joints_coco"] = coco + 1.0
    _, parts = FusionLoss()(pred, batch)
    assert parts["joints3d"].item() > expected + 1e-3


def test_place_at_centroid_moves_pelvis_onto_valid_points() -> None:
    from lidar_bedlam.scripts.score_baselines import place_at_centroid

    pts = torch.zeros(2, 8, 3, dtype=torch.float64)
    pts[0, :4] = torch.tensor([1.0, 2.0, 10.0])
    pts[1] = torch.tensor([-1.0, 0.0, 5.0])
    valid = torch.ones(2, 8, dtype=torch.bool)
    valid[0, 4:] = False  # padded rows must not pull the centroid
    joints = torch.zeros(2, 24, 3, dtype=torch.float64)
    joints[:, 0] = torch.tensor([0.5, 0.5, 0.5])
    pred = {
        "vertices": torch.zeros(2, 6890, 3, dtype=torch.float64),
        "joints3d": joints,
        "transl": torch.zeros(2, 3, dtype=torch.float64),
        "box3d": torch.zeros(2, 7, dtype=torch.float64),
    }
    out = place_at_centroid(pred, {"points": pts, "points_valid": valid})
    assert torch.allclose(out["joints3d"][0, 0], pts[0, 0])
    assert torch.allclose(out["joints3d"][1, 0], pts[1, 0])
    delta = out["joints3d"][:, 0] - joints[:, 0]
    assert torch.allclose(out["transl"], delta)
    assert torch.allclose(out["box3d"][:, :3], delta)
    assert torch.allclose(out["vertices"][:, 0], delta)


def test_pose_prior_is_zero_at_the_mean_and_masked(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from lidar_bedlam.losses.pose_prior import PosePrior
    from lidar_bedlam.losses.smpl import LossWeights

    mean = np.tile(np.eye(3), (23, 1, 1))
    mean[19] = rodrigues(torch.tensor([[0.5, 0.0, 0.0]])).numpy()[0]
    stats = tmp_path / "prior.npz"
    np.savez(stats, mean_rot=mean, sigma=np.full(23, 0.2), count=np.array(1))
    prior = PosePrior(stats, joints=(20, 21))  # wrists
    at_mean = torch.from_numpy(mean).float()[None].repeat(2, 1, 1, 1)
    assert torch.allclose(prior(at_mean), torch.zeros(2), atol=1e-4)
    off = at_mean.clone()
    off[1, 19] = torch.eye(3)  # 0.5 rad away from the mean: (0.5/0.2)^2 / 2
    e = prior(off)
    assert abs(float(e[0])) < 1e-4 and abs(float(e[1]) - 3.125) < 1e-2
    # in the fusion loss only rows without a mesh label pay for it
    pred = {"body_pose": off, "betas": torch.zeros(2, 10)}
    batch = {"has_smpl": torch.tensor([False, True])}
    loss = FusionLoss(LossWeights(pose_prior=1.0), prior=prior)
    assert loss.prior is not None
    energy = loss.prior(as_rotmats(pred["body_pose"], 23))
    from lidar_bedlam.losses.smpl import _masked_mean

    assert float(_masked_mean(energy, ~batch["has_smpl"])) < 1e-4


def test_ground_losses_penalise_floating_only() -> None:
    from lidar_bedlam.losses.smpl import ground_box_loss, ground_lidar_loss

    # two meshes of 4 vertices: bottom (max y) at 1.0 m and at 0.6 m
    verts = torch.zeros(2, 4, 3)
    verts[0, :, 1] = torch.tensor([0.0, 0.5, 1.0, 0.2])
    verts[1, :, 1] = torch.tensor([0.0, 0.5, 0.6, 0.2])
    batch = {
        # box bottom = cy + h/2 = 0.1 + 0.9 = 1.0 for both rows
        "box3d": torch.tensor([[0.0, 0.1, 8.0, 0.6, 1.8, 0.6, 0.0]] * 2),
        "has_box3d": torch.tensor([True, True]),
        # lowest return at y = 1.0 (the sole) for both rows
        "points": torch.tensor([[[0.0, 1.0, 8.0], [0.0, 0.3, 8.0]]] * 2),
        "points_valid": torch.ones(2, 2, dtype=torch.bool),
    }
    box = ground_box_loss(verts, batch)
    lidar = ground_lidar_loss(verts, batch)
    # row 0 is grounded (0 beyond the tolerance), row 1 floats by 0.4 m
    assert box.item() == pytest.approx((0.0 + (0.4 - 0.05)) / 2)
    assert lidar.item() == pytest.approx((0.0 + (0.4 - 0.05)) / 2)
    # sinking below the lowest return is not a LiDAR violation
    verts[1, :, 1] += 0.8  # bottom at 1.4 m
    assert ground_lidar_loss(verts, batch).item() == pytest.approx(0.0)
    assert ground_box_loss(verts, batch).item() == pytest.approx(
        (0.4 - 0.05) / 2
    )
    # rows without a box or without points contribute nothing
    batch["has_box3d"] = torch.tensor([False, False])
    batch["points_valid"] = torch.zeros(2, 2, dtype=torch.bool)
    assert ground_box_loss(verts, batch).item() == 0.0
    assert ground_lidar_loss(verts, batch).item() == 0.0


def test_summary_reports_floating_height() -> None:
    from lidar_bedlam.metrics.protocol import SampleMetrics, summarize

    def s(ground: float) -> SampleMetrics:
        return SampleMetrics(
            "k", "d", 1.0, 1.0, 1.0, 0.1, 10.0, 0.5, 0.5, ground_m=ground
        )

    r = summarize([s(-0.2), s(0.1), s(float("nan"))])
    assert r.float_m == pytest.approx(0.1)  # (0.2 + 0) / 2
    assert r.ground_abs_m == pytest.approx(0.15)
    assert (
        summarize([s(float("nan"))]).float_m
        != summarize([s(float("nan"))]).float_m
    )  # nan


def test_shape_prior_only_on_rows_without_mesh() -> None:
    import torch

    from lidar_bedlam.losses.smpl import shape_prior_loss

    betas = torch.tensor([[3.0] * 10, [1.0] * 10, [0.0] * 10])
    batch = {"has_smpl": torch.tensor([1, 0, 0])}
    # labelled row ignored; mean beta^2 of the other two = (1 + 0) / 2
    assert torch.isclose(shape_prior_loss(betas, batch), torch.tensor(0.5))
    all_labelled = {"has_smpl": torch.ones(3)}
    assert shape_prior_loss(betas, all_labelled).item() == 0.0
