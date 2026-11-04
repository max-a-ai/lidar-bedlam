"""The LiDAR-HMR port reproduces the original on real person clouds.

The bundle written by ``export_lidar_hmr.py`` carries eight Waymo
clouds and the original model's outputs on them; the port must match
them to the millimetre. Skipped when the bundle is not on this machine.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

BUNDLE = Path(
    "resources/pretrained-checkpoints/lidar-hmr/lidar_hmr_port.pt"
).resolve()
pytestmark = pytest.mark.skipif(
    not BUNDLE.exists(), reason="LiDAR-HMR bundle not exported here"
)


@pytest.fixture(scope="module")
def bundle() -> dict[str, object]:
    from lidar_bedlam.models.lidar_hmr.net import load_bundle

    return load_bundle(BUNDLE)


# 1,024 rows repeat each return ~5x on Waymo; the hard vote threshold then
# flips on more near-ties than at 512, hence the looser bound
@pytest.mark.parametrize(("n_points", "tol_mm"), [(1024, 6.0), (512, 1.0)])
def test_port_matches_original(
    bundle: dict[str, object], n_points: int, tol_mm: float
) -> None:
    from lidar_bedlam.models.lidar_hmr.net import build_lidar_hmr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_lidar_hmr(bundle, n_points).to(device)
    ref = bundle["ref"]
    assert isinstance(ref, dict)
    pcd = ref[f"pcd_{n_points}"].to(device)
    with torch.no_grad():
        out = model(pcd)
    want = ref[f"out_{n_points}"]
    for ours, theirs in (
        ("pose", "pose"),
        ("mesh_out", "mesh_out"),
        ("mesh_refine", "mesh_refine"),
    ):
        diff = (out[ours].float().cpu() - want[theirs]).abs()
        assert diff.max().item() * 1000 < tol_mm, (ours, diff.max())
        assert diff.mean().item() * 1000 < tol_mm / 5
    betas = (out["pose_beta"].cpu() - want["betas"]).abs().max().item()
    assert betas < 1e-2
    assert model.pmg.pct_pose.encoder.overflow_count() == 0


def test_soft_vote_equals_loop() -> None:
    from lidar_bedlam.models.lidar_hmr.prn import soft_vote

    g = torch.Generator().manual_seed(0)
    seg = torch.randn(3, 16, 50, generator=g) * 3
    reg = torch.randn(3, 3, 50, generator=g) * 0.1
    xyz = torch.randn(3, 50, 3, generator=g)
    pose = soft_vote(seg, reg, xyz)
    prob = torch.softmax(seg.transpose(1, 2), 2)
    votes = reg.transpose(1, 2) + xyz
    for b in range(3):
        mask = (prob[b, :, -1] < 0.6) & (prob[b].amax(1) > 0.6)
        cls = prob[b, mask]
        k = cls / (cls.sum(0, keepdim=True) + 1e-8)
        expect = (k.T @ votes[b, mask])[:15]
        assert torch.allclose(pose[b], expect, atol=1e-5)


def test_procrustes_recovers_rotation() -> None:
    from lidar_bedlam.models.lidar_hmr.meshik import procrustes_rotation

    g = torch.Generator().manual_seed(1)
    a = torch.randn(4, 20, 3, generator=g)
    q, _ = torch.linalg.qr(torch.randn(4, 3, 3, generator=g))
    q = q * torch.det(q)[:, None, None].sign()  # proper rotations
    b = a @ q.transpose(1, 2)
    s = a.transpose(1, 2) @ b  # the original's T0ᵀ P0 layout
    rot = procrustes_rotation(s)
    assert torch.allclose(rot, q, atol=1e-5)
    zero = procrustes_rotation(torch.zeros(1, 3, 3))
    assert torch.equal(zero[0], torch.eye(3))


def test_jacobi_procrustes_equals_svd_solution() -> None:
    """Including reflections (det S < 0), ill conditioning and repeated
    singular values, where the SVD's reflection rule must be matched."""
    from lidar_bedlam.models.lidar_hmr.meshik import (
        procrustes_rotation,
        procrustes_rotation_svd,
    )

    g = torch.Generator().manual_seed(2)
    cases = [torch.randn(500, 3, 3, generator=g)]
    flipped = torch.randn(500, 3, 3, generator=g)
    flipped[:, :, 2] *= -1
    cases.append(flipped)
    q1, _ = torch.linalg.qr(torch.randn(300, 3, 3, generator=g))
    q2, _ = torch.linalg.qr(torch.randn(300, 3, 3, generator=g))
    for sv in ([1.0, 0.1, 1e-3], [1.0, 0.5, 0.5], [1.0, 1.0, 1.0]):
        d = torch.diag_embed(torch.tensor([sv]).expand(300, 3))
        cases.append(q1 @ d @ q2)
    for s in cases:
        want = procrustes_rotation_svd(s)
        got = procrustes_rotation(s)
        assert (got - want).abs().max() < 1e-4
        assert torch.allclose(torch.det(got), torch.ones(len(s)), atol=1e-4)


def test_ik_stages_keep_index_order_semantics() -> None:
    from lidar_bedlam.models.lidar_hmr.meshik import NUM_JOINTS, ik_stages

    parents = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14]
    parents += [16, 17, 18, 19, 20, 21]
    rng = np.random.default_rng(0)
    weights = np.zeros((600, NUM_JOINTS))
    idx = [np.arange(25 * j, 25 * j + 25) for j in range(NUM_JOINTS)]
    for j in range(NUM_JOINTS):  # weight on itself, its parent, a sibling
        weights[idx[j], j] = 1.0
        if parents[j] >= 0:
            weights[idx[j], parents[j]] = 0.5
        other = int(rng.integers(0, NUM_JOINTS))
        weights[idx[j], other] = 0.1
    stages = ik_stages(parents, weights, idx)
    order = {j: s for s, joints in enumerate(stages) for j in joints}
    assert sorted(order) == list(range(1, NUM_JOINTS))
    for i in range(1, NUM_JOINTS):
        touched = np.flatnonzero(weights[idx[i]].max(0) > 0).tolist()
        for k in touched:
            if 1 <= k < i:
                assert order[k] < order[i]
            elif k > i:
                assert order[k] >= order[i]
        if parents[i] >= 1:
            assert order[parents[i]] < order[i]


def test_grid_pool_merges_voxels() -> None:
    from lidar_bedlam.models.lidar_hmr.ptv2 import GridPool, Points

    pool = GridPool(4, 4, grid_size=1.0).eval()
    coord = torch.tensor(
        [[[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [1.5, 0.0, 0.0], [9.0, 9.0, 9.0]]]
    )
    valid = torch.tensor([[True, True, True, False]])
    feat = torch.arange(16.0).reshape(1, 4, 4)
    pooled, cluster, n = pool(Points(coord, feat, valid), cap=8)
    assert n.tolist() == [2]
    assert pooled.valid[0].tolist() == [True, True] + [False] * 6
    assert cluster[0, :3].tolist() == [0, 0, 1]
    assert torch.allclose(pooled.coord[0, 0], torch.tensor([0.15, 0.0, 0.0]))
