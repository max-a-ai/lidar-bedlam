"""The same Waymo training records under pseudo-GT v1, v2 and v3.

One row per record: the crop with each version's mesh projected through
the crop intrinsics (Waymo's 2D keypoints as white dots), then a front and
a side view of the LiDAR returns, the three meshes and the 13 labelled 3D
keypoints. The panel titles carry what each fit reports about itself:
keypoint error, LiDAR-to-mesh chamfer, label confidence and the shape
norm |beta| (real bodies sit near 3; the keypoint-only trainings drifted
to 12-17).

Records are those with a mesh in all three versions, ordered by a hash of
their key, so no metric picks them::

    .venv/bin/python lidar_bedlam/scripts/plot_pseudo_gt_versions.py \\
        --n 6 --out outputs/figures/pseudo_gt_versions.png
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lidar_bedlam.body.smpl import SmplModel, SmplParams  # noqa: E402
from lidar_bedlam.data.schema import WAYMO15_TO_COCO17  # noqa: E402
from lidar_bedlam.generate.records import Shard  # noqa: E402

Array = NDArray[Any]
DATA = Path("resources/data/generated")
VERSIONS = (
    ("v1", "real/v1_pseudo", "#8a8f98"),
    ("v2", "real/v1_pseudo2", "#2f6fd0"),
    ("v3", "real/v1_pseudo3", "#d0402f"),
)
WSEL = np.nonzero(WAYMO15_TO_COCO17 >= 0)[0]
CSEL = WAYMO15_TO_COCO17[WSEL]


@dataclass
class Fit:
    """One version's label of one record."""

    verts: Array
    betas: Array
    kp_err_mm: float
    chamfer_mm: float
    conf: float


def shards(folder: Path) -> list[Shard]:
    """Record shards of a label set (the v1 ``.fit.npz`` sidecars excluded)."""
    return [
        Shard(p)
        for p in sorted(folder.glob("waymo_train_*.npz"))
        if ".fit." not in p.name
    ]


def index(sets: list[Shard]) -> dict[str, tuple[Shard, int]]:
    """Record key -> (shard, row) for rows that carry a mesh."""
    out: dict[str, tuple[Shard, int]] = {}
    for sh in sets:
        has = sh.array("has_smpl")
        for i, k in enumerate(sh.array("key")):
            if bool(has[i]):
                out[str(k)] = (sh, i)
    return out


def _scalar(sh: Shard, name: str, i: int, scale: float = 1.0) -> float:
    return float(sh.array(name)[i]) * scale if sh.has(name) else float("nan")


def fit(smpl: SmplModel, sh: Shard, i: int) -> Fit:
    """Mesh and self-reported quality of one label."""
    params = SmplParams(
        *(
            sh.row(k, i).astype(np.float64)
            for k in ("global_orient", "body_pose", "betas", "transl")
        )
    )
    verts, _ = smpl.forward(params)
    return Fit(
        verts=verts,
        betas=params.betas,
        kp_err_mm=_scalar(sh, "pseudo_kp_error_m", i, 1000.0),
        chamfer_mm=_scalar(sh, "pseudo_chamfer_m", i, 1000.0),
        conf=_scalar(sh, "label_conf", i),
    )


def project(k: Array, pts: Array) -> Array:
    """Pinhole projection of camera-frame points."""
    z = np.clip(pts[:, 2], 1e-3, None)
    return np.stack(
        [k[0, 0] * pts[:, 0] / z + k[0, 2], k[1, 1] * pts[:, 1] / z + k[1, 2]],
        -1,
    )


def kp_error_mm(
    smpl: SmplModel, verts: Array, kp15: Array, ok: Array
) -> float:
    """Mean distance of the mesh's COCO joints to the 13 Waymo keypoints."""
    sel = ok[WSEL]
    if not sel.any():
        return float("nan")
    joints = smpl.coco_joints(verts)[CSEL][sel]
    return float(
        np.linalg.norm(joints - kp15[WSEL][sel], axis=1).mean() * 1000
    )


def wire(ax: Any, uv: Array, faces: Array, colour: str) -> None:
    """Every third triangle as a thin outline."""
    tri = uv[faces[::3]][:, [0, 1, 2, 0]]
    for t in tri:
        ax.plot(t[:, 0], t[:, 1], color=colour, lw=0.25, alpha=0.55)


def side(
    ax: Any, cloud: Array, fits: dict[str, Fit], kp: Array, axis: int
) -> None:
    """Orthographic view: x (axis 0) or z (axis 2) against height (-y)."""
    centre = np.mean([f.verts.mean(0) for f in fits.values()], 0)
    ax.scatter(
        cloud[:, axis] - centre[axis],
        -(cloud[:, 1] - centre[1]),
        s=2,
        c="#222222",
        alpha=0.6,
        lw=0,
    )
    for (_name, _folder, colour), f in zip(
        VERSIONS, fits.values(), strict=True
    ):
        v = f.verts[::4]
        ax.scatter(
            v[:, axis] - centre[axis],
            -(v[:, 1] - centre[1]),
            s=0.4,
            c=colour,
            alpha=0.35,
            lw=0,
        )
    ax.scatter(
        kp[:, axis] - centre[axis],
        -(kp[:, 1] - centre[1]),
        s=14,
        c="#f2b705",
        edgecolors="black",
        linewidths=0.4,
        zorder=5,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-0.9, 0.9)
    ax.set_ylim(-1.1, 1.1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("front (x)" if axis == 0 else "side (depth)", fontsize=7)


def pick(keys: list[str], n: int) -> list[str]:
    """``n`` keys by hash, one per sequence while there are enough."""
    ordered = sorted(keys, key=lambda k: hashlib.sha1(k.encode()).hexdigest())
    seen: set[str] = set()
    out: list[str] = []
    for k in ordered:
        seq = k.rsplit("/", 1)[0]
        if seq in seen:
            continue
        seen.add(seq)
        out.append(k)
        if len(out) == n:
            break
    return out


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    smpl = SmplModel(args.data / "body_models")
    faces = np.asarray(smpl.faces, dtype=np.int64)
    idx = {name: index(shards(args.data / f)) for name, f, _ in VERSIONS}
    common = sorted(set.intersection(*(set(d) for d in idx.values())))
    keys = pick(common, args.n)
    sys.stdout.write(
        " ".join(f"{n}: {len(d)} meshes" for n, d in idx.items())
        + f", {len(common)} in all three; plotting {len(keys)}\n"
    )
    fig, axes = plt.subplots(
        len(keys), 5, figsize=(13.5, 2.9 * len(keys)), squeeze=False
    )
    lines = []
    for row, key in enumerate(keys):
        fits = {n: fit(smpl, *idx[n][key]) for n, _, _ in VERSIONS}
        base, i = idx["v1"][key]
        image = base.array("image")[i]
        k = base.array("intrinsics")[i].astype(np.float64)
        kp2d = base.array("kp2d")[i]
        kp15 = base.array("joints3d")[i][:15].astype(np.float64)
        ok = base.array("joints3d_valid")[i][:15].astype(bool)
        cloud = base.scan(i, "real").points.astype(np.float64)
        rng = float(np.linalg.norm(fits["v3"].verts.mean(0)))
        for col, (name, _f, colour) in enumerate(VERSIONS):
            ax = axes[row, col]
            ax.imshow(image)
            wire(ax, project(k, fits[name].verts), faces, colour)
            vis = kp2d[:, 2] > 0
            ax.scatter(kp2d[vis, 0], kp2d[vis, 1], s=6, c="white", lw=0)
            ax.set_xlim(0, image.shape[1])
            ax.set_ylim(image.shape[0], 0)
            ax.axis("off")
            f = fits[name]
            err = kp_error_mm(smpl, f.verts, kp15, ok)
            ax.set_title(
                f"{name}: kp {err:.0f} mm, |β| {np.linalg.norm(f.betas):.1f}"
                + (f", conf {f.conf:.2f}" if np.isfinite(f.conf) else ""),
                fontsize=7,
                color=colour,
            )
            lines.append(
                f"{key}\t{name}\tkp_mm={err:.1f}\tbeta_norm="
                f"{np.linalg.norm(f.betas):.2f}\tchamfer_mm={f.chamfer_mm:.1f}"
                f"\tconf={f.conf:.3f}"
            )
        side(axes[row, 3], cloud, fits, kp15[ok], 0)
        side(axes[row, 4], cloud, fits, kp15[ok], 2)
        axes[row, 0].text(
            -8,
            128,
            f"{key.split('/')[-2][:14]}\n{rng:.1f} m, {len(cloud)} pts",
            fontsize=6,
            rotation=90,
            va="center",
            ha="right",
        )
    fig.suptitle(
        "Waymo pseudo-GT, same records: v1 grey, v2 blue, v3 red; "
        "LiDAR black, Waymo 3D keypoints yellow, 2D keypoints white. "
        "kp = raw mesh-joint to keypoint distance, no convention offset",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    args.out.with_suffix(".tsv").write_text("\n".join(lines) + "\n")
    sys.stdout.write(f"wrote {args.out} and {args.out.with_suffix('.tsv')}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
