"""Sensor-modality dropout and the forced single-sensor evaluation."""

from __future__ import annotations

import pytest
import torch

from lidar_bedlam.train.modality import drop_modalities, force_modality


def _batch(n: int = 8) -> dict[str, torch.Tensor]:
    valid = torch.ones(n, 5, dtype=torch.bool)
    valid[0] = False  # an empty cloud
    has_image = torch.ones(n, dtype=torch.bool)
    has_image[1] = False  # a LiDAR-only record
    return {
        "points": torch.randn(n, 5, 3),
        "points_valid": valid,
        "has_image": has_image,
    }


def test_dropout_never_removes_both_and_respects_absent_sensors() -> None:
    g = torch.Generator().manual_seed(0)
    seen_img_only = seen_pts_only = False
    for _ in range(50):
        b = _batch()
        out = drop_modalities(b, 0.5, 0.5, g)
        has_img, has_pts = out["has_image"], out["has_points"]
        assert (has_img | has_pts).all()
        assert not has_pts[0] and has_img[0]  # empty cloud keeps its image
        assert not has_img[1] and has_pts[1]  # LiDAR-only keeps its points
        dropped = b["points_valid"].any(1) & ~out["points_valid"].any(1)
        assert (out["points"][dropped] == 0).all()
        seen_img_only |= bool((has_img & ~has_pts)[2:].any())
        seen_pts_only |= bool((~has_img & has_pts)[2:].any())
    assert seen_img_only and seen_pts_only


def test_dropout_off_is_identity() -> None:
    b = _batch()
    assert drop_modalities(b, 0.0, 0.0) is b


def test_force_modality_variants() -> None:
    b = _batch()
    img = force_modality(b, "image")
    assert img["has_image"][0] and img["has_image"][2:].all()
    assert not img["has_image"][1]  # the LiDAR-only record has no image
    assert not img["has_points"][2:].any()
    assert not img["has_points"][0] and img["has_points"][1]  # LiDAR-only
    pts = force_modality(b, "points")
    assert pts["has_points"][1:].all()
    assert not pts["has_image"][2:].any()
    assert pts["has_image"][0]  # the empty cloud keeps its image
    assert force_modality(b, "both") is b


def test_fusion_model_substitutes_no_points_token() -> None:
    from lidar_bedlam.models.fusion import ModelConfig, SelectiveFusionModel
    from lidar_bedlam.models.vit import VIT_TINY

    model = SelectiveFusionModel(
        ModelConfig(
            vit=VIT_TINY, dim=32, num_heads=4, num_layers=1, point_tokens=4,
            point_knn=4, use_backbone=False, transl_anchor="points",
        )
    ).eval()  # fmt: skip
    with torch.no_grad():
        model.no_points.fill_(3.0)
    b = 2
    batch = {
        "tokens": torch.randn(b, 4, VIT_TINY.embed_dim),
        "points": torch.randn(b, 16, 3) + torch.tensor([0.0, 0.0, 8.0]),
        "points_valid": torch.ones(b, 16, dtype=torch.bool),
        "intrinsics": torch.tensor(
            [[[500.0, 0, 128], [0, 500, 128], [0, 0, 1]]]
        ).expand(b, 3, 3),
        "has_image": torch.tensor([True, True]),
    }
    with torch.no_grad():
        full = model(batch)
        only_img = model(force_modality(batch, "image"))
        only_pts = model(force_modality(batch, "points"))
    for out in (full, only_img, only_pts):
        assert torch.isfinite(out["transl"]).all()
    assert not torch.allclose(full["transl"], only_img["transl"])
    # without points the translation comes from the camera parameterisation
    assert not torch.allclose(only_img["transl"], only_pts["transl"])


def test_camera_features_and_normalised_depth_scale_with_focal() -> None:
    from lidar_bedlam.models.fusion import (
        camera_features,
        translation_from_raw,
    )

    k = torch.tensor([[[500.0, 0, 128], [0, 500, 128], [0, 0, 1]]])
    k2 = k.clone()
    k2[:, 0, 0] = k2[:, 1, 1] = 1000.0
    f = camera_features(torch.cat([k, k2]), 256)
    assert f.shape == (2, 4)
    assert torch.allclose(f[:, 2:], torch.zeros(2, 2))  # centred
    assert (f[1, 0] - f[0, 0]).item() == pytest.approx(
        torch.log(torch.tensor(2.0)).item()
    )
    raw = torch.tensor([[0.0, 0.0, 0.0]])
    z1 = translation_from_raw(raw, k, 256, normalised=True)[0, 2]
    z2 = translation_from_raw(raw, k2, 256, normalised=True)[0, 2]
    assert z1.item() == pytest.approx(500 / 256)
    assert z2.item() == pytest.approx(2 * z1.item())  # same crop, 2x focal
    plain = translation_from_raw(raw, k2, 256)[0, 2]
    assert plain.item() == pytest.approx(1.0)


def test_relative_placement_loss_divides_camera_rows_by_depth() -> None:
    from lidar_bedlam.losses.smpl import camera_row_scale, translation_loss

    batch = {
        "transl": torch.tensor([[0.0, 0.0, 25.0], [0.0, 0.0, 25.0]]),
        "has_smpl": torch.tensor([True, True]),
        "has_points": torch.tensor([True, False]),
    }
    scale = camera_row_scale(batch)
    assert scale.tolist() == [1.0, 25.0]
    pred = batch["transl"] + torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0]])
    plain = translation_loss(pred, batch)
    rel = translation_loss(pred, batch, relative=True)
    assert plain.item() == pytest.approx(5.0)
    assert rel.item() == pytest.approx((5.0 + 5.0 / 25.0) / 2)
    assert translation_loss(
        pred,
        {k: v for k, v in batch.items() if k != "has_points"},
        relative=True,
    ).item() == pytest.approx(5.0)


def test_modality_diagnostics_counts_each_case() -> None:
    from lidar_bedlam.train.modality import modality_diagnostics

    batch = {
        "transl": torch.zeros(4, 3),
        "has_image": torch.tensor([True, True, False, True]),
        "has_points": torch.tensor([True, False, True, True]),
        "has_smpl": torch.tensor([True, True, True, False]),
    }
    pred = {"transl": torch.ones(4, 3)}
    d = modality_diagnostics(pred, batch)
    assert (
        d["diag/both/n"] == 1 and d["diag/img/n"] == 1 and d["diag/pts/n"] == 1
    )
    assert d["diag/img/transl_m"] == pytest.approx(3.0)
    assert modality_diagnostics(pred, {"transl": torch.zeros(4, 3)}) == {}


def test_load_init_weights_is_not_strict(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from lidar_bedlam.train.loop import load_init_weights

    a = torch.nn.Linear(2, 2)
    b = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 1))
    torch.save(
        {"model": {f"module.0.{k}": v for k, v in a.state_dict().items()}},
        tmp_path / "w.pt",
    )
    missing, unexpected = load_init_weights(b, tmp_path / "w.pt")
    assert (missing, unexpected) == (2, 0)
    lin = torch.nn.Linear(2, 2)
    c = torch.nn.Sequential(lin)
    assert load_init_weights(c, tmp_path / "w.pt", skip=("0.bias",)) == (1, 0)
    assert torch.equal(lin.weight, a.weight)
    assert not torch.equal(lin.bias, a.bias)
    first = b[0]
    assert isinstance(first, torch.nn.Linear)
    assert torch.equal(first.weight, a.weight)
