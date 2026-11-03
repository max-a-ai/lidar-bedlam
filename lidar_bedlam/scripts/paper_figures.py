"""Render the figures of the paper into ``.docs/latex-draft/figures/``.

One subcommand per figure plus ``all``; every figure is written as PDF
(vector where the content allows) and PNG (200 dpi). Widths follow the
two-column layout: single column 3.3 in, double column 7 in.

    uv run python lidar_bedlam/scripts/paper_figures.py all
    uv run python lidar_bedlam/scripts/paper_figures.py distance

The numbers behind the bar and line charts (figures ``distance``,
``scaling``, ``dropout``) are printed when the figure is rendered.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lidar_bedlam.body.smpl import SmplModel  # noqa: E402
from lidar_bedlam.data.bedlam import (  # noqa: E402
    CM_TO_M,
    BedlamFramesSource,
)
from lidar_bedlam.data.schema import Sample  # noqa: E402
from lidar_bedlam.lidar.simulate import (  # noqa: E402
    PRESETS,
    select_mask,
    simulate,
)
from lidar_bedlam.utils import showcase as sc  # noqa: E402
from lidar_bedlam.utils.io import read_exr_depth  # noqa: E402
from lidar_bedlam.utils.viz import draw_mask_outline, draw_points  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / ".docs" / "latex-draft" / "figures"
GEN = ROOT / "resources" / "data" / "generated"
BEDLAM_RAW = GEN / "bedlam_raw"
BODY_MODELS = GEN / "body_models"
HELMA = ROOT / "outputs" / "helma"
BASELINES_DIR = ROOT / "outputs" / "baselines"
OURS_DIR = ROOT / "outputs" / "ours" / "m-boxhead-v3"
CONFIG = ROOT / "configs" / "m_boxhead_v3.yaml"
CHECKPOINT = HELMA / "ckpt" / "m-boxhead-v3-000" / "last.pt"
MAIN_RUN = "m-boxhead-v3-000"

SINGLE, DOUBLE = 3.3, 7.0
RC: dict[str, Any] = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.framealpha": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}
# methods of the paper's comparison, label -> folder under outputs/baselines
PAPER_BASELINES = {
    "CameraHMR": "camerahmr-full",
    "SAM 3D Body": "sam3d-body",
    "PromptHMR": "prompthmr",
    "LiDAR-HMR": "lidar-hmr",
}
EXTRA_COLORS = {"SAM 3D Body": "mediumorchid", "PromptHMR": "teal"}
for _label, _color in EXTRA_COLORS.items():
    sc.COLORS.setdefault(_label, _color)
SPLITS = {
    "waymo_val": "Waymo",
    "sloper4d_test": "SLOPER4D",
    "threedpw_test": "3DPW",
}
SPLIT_COLORS = {
    "waymo_val": "#1f77b4",
    "sloper4d_test": "#ff7f0e",
    "threedpw_test": "#2ca02c",
}
DIST_BINS = ("0-10m", "10-20m", "20-30m")


def save(fig: Any, name: str) -> list[Path]:
    """Write ``name.pdf`` and ``name.png`` (200 dpi) and close the figure."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = [FIG_DIR / f"{name}.pdf", FIG_DIR / f"{name}.png"]
    fig.savefig(paths[0])
    fig.savefig(paths[1], dpi=200)
    plt.close(fig)
    for p in paths:
        print(
            f"wrote {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.0f} kB)"
        )
    return paths


def panel_label(ax: Any, text: str, color: str = "white") -> None:
    """Short label such as ``(a)`` in the top-left corner of an axis."""
    ax.text(
        0.02,
        0.97,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        fontweight="bold",
        color=color,
        bbox={"facecolor": "black", "alpha": 0.45, "pad": 1.5, "lw": 0},
        zorder=10,
    )


def _no_ticks(ax: Any) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


# --------------------------------------------------------------- 1. data


def _mask(s: Sample) -> NDArray[np.bool_]:
    assert s.mask is not None
    return s.mask


def _inside(s: Sample, margin: int = 1) -> bool:
    """Whether the person's box lies inside the image (not cut off)."""
    x0, y0, x1, y1 = s.bbox_xyxy
    h, w = s.image.shape[:2]
    return bool(
        x0 >= margin and y0 >= margin and x1 < w - margin and y1 < h - margin
    )


def _pick_frame(
    src: BedlamFramesSource,
    n_sequences: int = 16,
    override: int | None = None,
) -> tuple[int, list[int], Sample, NDArray[np.float64], list[Sample]]:
    """Choose a BEDLAM frame with 2-4 persons whose OS1-64 returns on the
    persons are the most numerous (sequences spread as in the notebook's
    ``load_bedlam``; the middle frame of each). ``override`` names the
    person-00 index of a frame directly.

    Returns the index, the frame's person indices, the sample, the depth
    map in metres and every person's sample.
    """
    metas = [src.meta(i) for i in range(len(src))]
    if override is not None:
        ids = [override]
    else:
        seqs = sorted({m.sequence for m in metas})
        picked = [
            seqs[i]
            for i in np.linspace(0, len(seqs) - 1, n_sequences).astype(int)
        ]
        ids = []
        for seq in picked:
            idx = [
                i
                for i, m in enumerate(metas)
                if m.sequence == seq and m.person == "00"
            ]
            ids.append(idx[len(idx) // 2])
    best: tuple[float, int] | None = None
    for i in ids:
        persons = src.frame_persons(i)
        if override is None and not 2 <= len(persons) <= 4:
            continue
        s = src.load(i)
        depth = read_exr_depth(src.depth_path(i)).astype(np.float64)
        ppl = [src.load(j) for j in persons]
        hit = np.zeros(_mask(s).shape, bool)
        for p in ppl:
            hit |= _mask(p)
        scan = simulate(
            depth * CM_TO_M,
            s.camera,
            PRESETS["OS1-64"],
            rng=np.random.default_rng(0),
        )
        n_on = len(select_mask(scan, hit).points)
        score = n_on if all(_inside(p) for p in ppl) else n_on / 10.0
        print(
            f"  candidate {i} {s.meta.key}: {len(ppl)} persons, "
            f"{n_on} OS1-64 returns on them"
        )
        if best is None or score > best[0]:
            best = (score, i)
    if best is None:
        raise RuntimeError("no BEDLAM frame with 2-4 persons found")
    i = best[1]
    s = src.load(i)
    depth = read_exr_depth(src.depth_path(i)).astype(np.float64) * CM_TO_M
    persons = src.frame_persons(i)
    return i, persons, s, depth, [src.load(j) for j in persons]


def _crop_person(ppl: list[Sample]) -> Sample:
    """The tallest person whose padded square crop lies in the image."""
    by_height = sorted(ppl, key=lambda p: -(p.bbox_xyxy[3] - p.bbox_xyxy[1]))
    for p in by_height:
        x0, y0, x1, y1 = p.bbox_xyxy
        side = max(x1 - x0, y1 - y0) * 1.5
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        h, w = p.image.shape[:2]
        if (
            cx - side / 2 >= 0
            and cx + side / 2 <= w
            and cy - side / 2 >= 0
            and cy + side / 2 <= h
        ):
            return p
    return by_height[0]


def _crop_window(
    s: Sample, pad_frac: float = 0.25
) -> tuple[float, float, float, float]:
    """Square window (x0, x1, y0, y1) around the person's box, shifted
    to stay inside the image."""
    x0, y0, x1, y1 = s.bbox_xyxy
    h, w = s.image.shape[:2]
    side = min(max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac), h, w)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = float(np.clip(cx - side / 2, 0, w - side))
    top = float(np.clip(cy - side / 2, 0, h - side))
    return left, left + side, top, top + side


def fig_data(frame: int | None = None) -> None:
    """A BEDLAM frame with the OS1-64 scan, its depth and masks, and one
    person at 32 / 64 / 128 / 256 channels."""
    src = BedlamFramesSource(BEDLAM_RAW, frame_stride=5)
    print(f"{len(src)} BEDLAM person-frames indexed")
    i, _persons, s, depth, ppl = _pick_frame(src, override=frame)
    print(f"frame {i}: {s.meta.key}, {len(ppl)} persons")
    rng = np.random.default_rng(0)
    scan = simulate(depth, s.camera, PRESETS["OS1-64"], rng=rng)
    hit = np.zeros(_mask(s).shape, bool)
    for p in ppl:
        hit |= _mask(p)
    on_person = select_mask(scan, hit)
    person = _crop_person(ppl)

    fig = plt.figure(figsize=(DOUBLE, 3.35))
    gs = fig.add_gridspec(
        2, 12, height_ratios=[1.0, 1.35], hspace=0.22, wspace=0.08
    )
    top = [fig.add_subplot(gs[0, 4 * k : 4 * k + 4]) for k in range(3)]
    bottom = [fig.add_subplot(gs[1, 3 * k : 3 * k + 3]) for k in range(4)]

    ax = top[0]
    ax.imshow(s.image)
    art = draw_points(ax, scan.pixel, scan.channel, size=0.25, cmap="turbo")
    cax = ax.inset_axes((0.60, 0.08, 0.36, 0.04))
    cb = fig.colorbar(art, cax=cax, orientation="horizontal")
    cb.set_label("channel (0 = top)", fontsize=6, color="white", labelpad=1)
    cb.ax.tick_params(labelsize=5, colors="white", length=2, pad=1)
    cb.outline.set_edgecolor("white")
    ax.set_title(f"RGB with OS1-64 returns ({len(scan.points)})")

    ax = top[1]
    d = np.where(depth < 1e4, depth, np.nan)
    art = ax.imshow(d, cmap="turbo", vmin=0, vmax=np.nanpercentile(d, 99))
    cax = ax.inset_axes((0.60, 0.08, 0.36, 0.04))
    cb = fig.colorbar(art, cax=cax, orientation="horizontal")
    cb.set_label("depth [m]", fontsize=6, color="white", labelpad=1)
    cb.ax.tick_params(labelsize=5, colors="white", length=2, pad=1)
    cb.outline.set_edgecolor("white")
    ax.set_title("rendered depth")

    ax = top[2]
    ax.imshow(s.image)
    outline = ["yellow", "cyan", "magenta", "lime"]
    for k, p in enumerate(ppl):
        draw_mask_outline(ax, _mask(p), outline[k % len(outline)])
    draw_points(ax, on_person.pixel, size=2.0)
    ax.set_title(
        f"{len(ppl)} person masks, {len(on_person.points)} returns on them"
    )
    for k, ax in enumerate(top):
        _no_ticks(ax)
        panel_label(ax, f"({'abc'[k]})")

    x0, x1, y0, y1 = _crop_window(person)
    pmask = _mask(person)
    for k, (ax, name) in enumerate(
        zip(bottom, ["OS1-32", "OS1-64", "OS1-128", "OS1-256"], strict=True)
    ):
        sel = select_mask(
            simulate(depth, s.camera, PRESETS[name], rng=rng), pmask
        )
        ax.imshow(s.image)
        size = 2.5 * float(np.sqrt(64 / PRESETS[name].channels))
        draw_points(ax, sel.pixel, sel.channel, size=size, cmap="turbo")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        _no_ticks(ax)
        ax.set_title(f"{PRESETS[name].channels} channels: {len(sel.points)}")
        panel_label(ax, f"({'defg'[k]})")
    save(fig, "data")


# -------------------------------------------------------- 2. qualitative


def _paper_tables(ours: Path, split: str) -> dict[str, Any]:
    """Ours and the paper's four baselines (where they ran on the split)."""
    all_tables = sc.load_tables(ours, BASELINES_DIR, split)
    tables: dict[str, Any] = {"ours": all_tables["ours"]}
    for label, folder in PAPER_BASELINES.items():
        if label in all_tables:
            tables[label] = all_tables[label]
            continue
        p = BASELINES_DIR / folder / f"{split}.npz"
        if p.exists():
            tables[label] = sc.MeshTable(p)
    return tables


def _median_record(metrics: dict[str, dict[str, Any]]) -> sc.Pick:
    """The record every method predicted whose errors of ours are closest
    to the medians (relative MPJPE and placement distance)."""
    keys = [
        k
        for k, m in metrics["ours"].items()
        if np.isfinite(m.transl_err_m)
        and all(k in metrics[n] for n in metrics)
    ]
    mpjpe = np.array([metrics["ours"][k].mpjpe for k in keys])
    transl = np.array([metrics["ours"][k].transl_err_m for k in keys])
    med_m, med_t = np.median(mpjpe), np.median(transl)
    dist = np.abs(mpjpe - med_m) / med_m + np.abs(transl - med_t) / med_t
    k = keys[int(np.argmin(dist))]
    return sc.Pick(k, f"median record ({med_m:.0f} mm, {med_t:.2f} m)")


def _choose(
    picks: list[sc.Pick], metrics: dict[str, dict[str, Any]], split: str
) -> list[tuple[str, sc.Pick]]:
    """Waymo: the median record and the far-range pick of
    ``pick_records``; other splits: the first pick."""
    if split.startswith("waymo"):
        out = [("typical", _median_record(metrics))]
        far = [p for p in picks if p.reason.startswith("far range")]
        if far:
            out.append(("hard", far[0]))
        return out
    return [("", picks[0])] if picks else []


def _row_figure(
    rec: dict[str, Any],
    tables: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    smpl: SmplModel,
    label: str,
) -> Any:
    """``comparison_figure`` resized to a double-column row, legend of the
    methods moved out of the bird's-eye panel to the right."""
    fig = sc.comparison_figure(
        rec, tables, metrics, smpl, mesh_style="surface", mesh_method="ours"
    )
    axes = fig.axes
    axes[0].set_title(label, fontsize=8)
    axes[1].set_title("bird's-eye view", fontsize=8)
    axes[2].set_title("side view", fontsize=8)
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].get_legend().remove()
    fig.set_size_inches(DOUBLE, 1.95)
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    new = fig.legend(
        handles,
        labels,
        loc="center left",
        bbox_to_anchor=(0.795, 0.5),
        fontsize=7,
        markerscale=6,
        title="MPJPE, placement",
        title_fontsize=7,
    )
    for h, t in zip(new.legend_handles, new.get_texts(), strict=True):
        if t.get_text() == "GT":
            h.set_sizes([40])
    return fig


def _cached_metrics(
    tables: dict[str, Any], split: str, smpl: SmplModel
) -> dict[str, dict[str, Any]]:
    """``per_record_metrics`` cached next to our predictions (one data
    pass per split takes minutes)."""
    cache = OURS_DIR / f"metrics_{split}.pkl"
    if cache.exists():
        with cache.open("rb") as fh:
            cached: dict[str, dict[str, Any]] = pickle.load(fh)  # noqa: S301
        if set(cached) == set(tables):
            return cached
    metrics = sc.per_record_metrics(tables, CONFIG, split, smpl)
    with cache.open("wb") as fh:
        pickle.dump(metrics, fh)
    return metrics


def fig_qualitative(device: str = "cuda") -> None:
    """Two Waymo, one SLOPER4D and one 3DPW record: crop with our mesh,
    bird's-eye and side views with every method's mesh."""
    paths = sc.run_model(CONFIG, CHECKPOINT, OURS_DIR, device=device)
    smpl = SmplModel(BODY_MODELS)
    rows: list[tuple[str, Any]] = []
    for split, name in SPLITS.items():
        tables = _paper_tables(paths[split], split)
        metrics = _cached_metrics(tables, split, smpl)
        index = sc.ValIndex(CONFIG, split)
        picks = sc.pick_records(metrics, split)
        for p in picks:
            print(f"  {split} pick: {p.key} - {p.reason}")
        for k, (kind, pick) in enumerate(_choose(picks, metrics, split)):
            print(f"  {split} row {k} ({kind or 'pick'}): {pick.key}")
            rec = index.row(pick.key)
            label = f"{name}: {kind or pick.reason.split(':')[0]}"
            fig = _row_figure(rec, tables, metrics, smpl, label)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300)
            buf.seek(0)
            rows.append((f"{split}/{k}", plt.imread(buf)))
            save(fig, f"qual_{split}_{k}")
    if not rows:
        raise RuntimeError("no records picked")
    ratios = [img.shape[0] / img.shape[1] for _, img in rows]
    fig, axes = plt.subplots(
        len(rows),
        1,
        figsize=(DOUBLE, DOUBLE * sum(ratios)),
        gridspec_kw={"height_ratios": ratios, "hspace": 0.0},
    )
    for ax, (_name, img) in zip(np.atleast_1d(axes), rows, strict=True):
        ax.imshow(img)
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "qualitative")


# -------------------------------------------------------------- 3. gates


def fig_gates() -> None:
    """Mean learned image gate per decoder layer and joint group."""
    from lidar_bedlam.models.selective_attention import JOINT_GROUPS

    path = OURS_DIR / "waymo_val.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run the qualitative figure first")
    with np.load(path) as z:
        gates = z["gates"].astype(np.float64)  # (N, L, G)
    names = [g.name.replace("_", " ") for g in JOINT_GROUPS]
    fig = sc.gates_figure(
        gates,
        names,
        "learned image gate per decoder layer and joint group (Waymo val)",
    )
    fig.set_size_inches(DOUBLE, 2.0)
    ax = fig.axes[0]
    mean = gates.mean(0)
    for layer in range(mean.shape[0]):
        for g in range(mean.shape[1]):
            v = mean[layer, g]
            ax.text(
                g,
                layer,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if abs(v - 0.5) > 0.3 else "black",
            )
    ax.set_xlabel("joint group")
    fig.tight_layout()
    print(f"gates over {len(gates)} records, layers x groups:")
    print(np.array2string(mean, precision=3))
    save(fig, "gates")


# ----------------------------------------------------------- 4. distance


def _load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def _ours_results() -> Path:
    """``results.json`` of the main model under ``outputs/ours`` (scored
    with ``score_baselines.py`` when missing)."""
    out = OURS_DIR / "results.json"
    if out.exists():
        return out
    from lidar_bedlam.scripts.score_baselines import main as score_main

    preds = [str(OURS_DIR / f"{s}.npz") for s in SPLITS]
    if not all(Path(p).exists() for p in preds):
        raise FileNotFoundError("run the qualitative figure first")
    code = score_main(
        ["--config", str(CONFIG), "--pred", *preds, "--out", str(out)]
    )
    if code or not out.exists():
        raise RuntimeError("scoring our predictions failed")
    return out


def _distance_series(split: str = "waymo_val") -> dict[str, dict[str, float]]:
    static = _load_json(BASELINES_DIR / "results_static.json")
    sam3d = _load_json(BASELINES_DIR / "results_sam3d.json")
    prompt = _load_json(BASELINES_DIR / "results_prompthmr.json")
    ours = _load_json(_ours_results())
    sources = {
        "CameraHMR": static["camerahmr-full"],
        "SAM 3D Body": sam3d["sam3d-body"],
        "PromptHMR": prompt["prompthmr"],
        "LiDAR-HMR": static["lidar-hmr"],
        "ours": ours[OURS_DIR.name],
    }
    return {
        label: {b: float(v) for b, v in res[split]["by_distance"].items()}
        for label, res in sources.items()
    }


def fig_distance() -> None:
    """Placement error per ground-truth distance bin on Waymo val."""
    series = _distance_series()
    for label, bins in series.items():
        print(
            f"  {label:12s}",
            {b: round(bins.get(b, float("nan")), 3) for b in DIST_BINS},
        )
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(DIST_BINS))
    for k, (label, bins) in enumerate(series.items()):
        ys = [bins.get(b, float("nan")) for b in DIST_BINS]
        pos = x - 0.4 + width * (k + 0.5)
        bars = ax.bar(
            pos,
            ys,
            width,
            label=label,
            color=sc.COLORS.get(label, "k"),
            edgecolor="white",
            linewidth=0.4,
        )
        for b, y in zip(bars, ys, strict=True):
            if np.isfinite(y):
                ax.annotate(
                    f"{y:.2f}",
                    (b.get_x() + b.get_width() / 2, y),
                    ha="center",
                    va="bottom",
                    fontsize=5,
                    xytext=(0, 1),
                    textcoords="offset points",
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("m", " m") for b in DIST_BINS])
    ax.set_xlabel("ground-truth distance")
    ax.set_ylabel("placement error [m]")
    ax.set_yscale("log")
    ax.set_ylim(0.03, 12.0)
    ax.grid(axis="y", alpha=0.3, which="both")
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=3, fontsize=6, columnspacing=0.8)
    fig.tight_layout()
    save(fig, "distance")


# ----------------------------------------------------------- 5. transfer

TRANSFER_RUNS = {
    "real only": "a-full-real-only-000",
    "synthetic only": "a-full-synth-only-000",
    "mixed 50/40/10": "a-full-main-mixed-000",
    "mixed 80/20": "a-full-mix80-001",
}
TRANSFER_STYLE = {
    "real only": ("0.45", "-"),
    "synthetic only": ("0.1", ":"),
    "mixed 50/40/10": (sc.COLORS["ours"], "-"),
    "mixed 80/20": ("royalblue", "--"),
}


def _metrics_file(run: str) -> Path:
    for p in (
        HELMA / run / "metrics.jsonl",
        HELMA / "runs" / run / "metrics.jsonl",
    ):
        if p.exists():
            return p
    raise FileNotFoundError(f"no metrics.jsonl for {run} under {HELMA}")


def fig_transfer() -> None:
    """Waymo and SLOPER4D validation MPJPE over training for the data
    mixtures of the knowledge-transfer experiment."""
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 3.3), sharex=True)
    panels = [
        (axes[0], "val/waymo_val/mpjpe", "Waymo val"),
        (axes[1], "val/sloper4d_test/mpjpe", "SLOPER4D test"),
    ]
    for label, run in TRANSFER_RUNS.items():
        lines = sc._val_lines(_metrics_file(run))
        steps = [ln["step"] / 1000 for ln in lines]
        color, style = TRANSFER_STYLE[label]
        for ax, key, _ in panels:
            ax.plot(
                steps,
                [ln[key] for ln in lines],
                style,
                color=color,
                lw=1.2,
                label=label,
            )
        print(
            f"  {label:15s} {run}: final step {lines[-1]['step']}, "
            f"Waymo {lines[-1][panels[0][1]]:.1f}, "
            f"SLOPER4D {lines[-1][panels[1][1]]:.1f} mm"
        )
    for ax, _, name in panels:
        ax.set_ylabel("MPJPE [mm]")
        ax.set_title(name, loc="left")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=6)
    axes[1].set_xlabel("training step [k]")
    fig.tight_layout(h_pad=0.6)
    save(fig, "transfer")


# ------------------------------------------------------------ 6. scaling

SCALE_RUNS = {
    2: "v2-scale-2x-000",
    4: "v2-scale-4x-000",
    8: "v2-scale-8x-000",
    16: "v2-scale-16x-000",
    32: "v2-scale-32x-000",
    85: "v2-scale-full-000",
}
RATIO_RUNS = {
    90: "b-ratio-90-001",
    80: "b-ratio-80-001",
    70: "b-ratio-70-001",
    60: "b-ratio-60-001",
    50: "b-ratio-50-000",
}


def last_val(run: str) -> tuple[dict[str, dict[str, float]], str]:
    """Final validation numbers of a run, split -> metric -> value, and
    where they came from.

    Preference: the last ``val_*.json`` under ``outputs/helma/<run>``, the
    full-set evaluation ``outputs/helma/eval/<run>-last.json``, else the
    last validation line of the run's ``metrics.jsonl``.
    """
    vals = sorted((HELMA / run).glob("val_*.json"))
    if vals:
        data = _load_json(vals[-1])
        res = data.get("results", data)
        return {
            s: {k: float(v) for k, v in m.items() if _is_number(v)}
            for s, m in res.items()
        }, str(vals[-1].relative_to(ROOT))
    ev = HELMA / "eval" / f"{run}-last.json"
    if ev.exists():
        res = _load_json(ev)["results"]
        return {
            s: {k: float(v) for k, v in m.items() if _is_number(v)}
            for s, m in res.items()
        }, str(ev.relative_to(ROOT))
    lines = sc._val_lines(_metrics_file(run))
    last = lines[-1]
    out: dict[str, dict[str, float]] = {}
    for key, v in last.items():
        if key.startswith("val/") and _is_number(v):
            _, split, metric = key.split("/", 2)
            if metric == "transl_err":
                metric = "transl_err_m"
            out.setdefault(split, {})[metric] = float(v)
    return out, f"metrics.jsonl step {last['step']}"


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _mpjpe_table(
    runs: dict[int, str],
) -> dict[str, list[float]]:
    table: dict[str, list[float]] = {s: [] for s in SPLITS}
    for x, run in runs.items():
        vals, source = last_val(run)
        for split in SPLITS:
            table[split].append(vals.get(split, {}).get("mpjpe", np.nan))
        print(
            f"  x={x:3d} {run:20s} "
            + " ".join(f"{SPLITS[s]} {table[s][-1]:.1f}" for s in SPLITS)
            + f"  [{source}]"
        )
    return table


def fig_scaling() -> None:
    """MPJPE versus synthetic pool size and versus synthetic share."""
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 2.1), sharey=True)
    print("synthetic pool size (x Waymo train):")
    pool = _mpjpe_table(SCALE_RUNS)
    print("synthetic share [%]:")
    share = _mpjpe_table(RATIO_RUNS)
    xs_pool = list(SCALE_RUNS)
    xs_share = list(RATIO_RUNS)
    for split, name in SPLITS.items():
        axes[0].plot(
            xs_pool,
            pool[split],
            "o-",
            ms=3,
            lw=1.2,
            color=SPLIT_COLORS[split],
            label=name,
        )
        axes[1].plot(
            xs_share,
            share[split],
            "o-",
            ms=3,
            lw=1.2,
            color=SPLIT_COLORS[split],
            label=name,
        )
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(xs_pool)
    axes[0].set_xticklabels([f"{x}x" for x in xs_pool])
    axes[0].minorticks_off()
    axes[0].set_xlabel("synthetic pool [x Waymo train]")
    axes[1].set_xticks(xs_share)
    axes[1].set_xlabel("synthetic share [%]")
    axes[1].invert_xaxis()
    axes[0].set_ylabel("MPJPE [mm]")
    for ax in axes:
        ax.grid(alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.2)
    save(fig, "scaling")


# ------------------------------------------------------------ 7. dropout

DROP_RUN = "d-drop-p30-warm-000"
DROP_CASES = {
    "waymo_val": "both",
    "waymo_val_img": "image",
    "waymo_val_pts": "points",
}


def fig_dropout() -> None:
    """Waymo val MPJPE and placement error of the modality-dropout run
    under both sensors, image only and points only, next to the main
    model (both sensors)."""
    drop, drop_src = last_val(DROP_RUN)
    ref, ref_src = last_val(MAIN_RUN)
    labels = [
        "main model (both)",
        "dropout run (both)",
        "image only",
        "points only",
    ]
    colors = ["0.6", sc.COLORS["ours"], "royalblue", "darkorange"]
    panels = [
        ("mpjpe", "MPJPE [mm]", "{:.1f}"),
        ("transl_err_m", "placement error [m]", "{:.2f}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(SINGLE, 2.2))
    for ax, (metric, ylabel, fmt) in zip(axes, panels, strict=True):
        ys = [ref["waymo_val"][metric]] + [drop[s][metric] for s in DROP_CASES]
        print(
            f"  {ylabel}: "
            + ", ".join(
                f"{lb} {y:.3f}" for lb, y in zip(labels, ys, strict=True)
            )
        )
        bars = ax.bar(range(len(ys)), ys, color=colors, width=0.7)
        for b, y in zip(bars, ys, strict=True):
            ax.annotate(
                fmt.format(y),
                (b.get_x() + b.get_width() / 2, y),
                ha="center",
                va="bottom",
                fontsize=6,
                xytext=(0, 1),
                textcoords="offset points",
            )
        ax.set_xticks([])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(ys) * 1.18)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    print(f"  sources: {DROP_RUN} [{drop_src}], {MAIN_RUN} [{ref_src}]")
    fig.legend(
        bars,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=6.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.0)
    save(fig, "dropout")


# ------------------------------------------------------------- 8. teaser


def _crop_white(img: NDArray[np.uint8], thresh: int = 245) -> Any:
    """Cut the uniform near-white border of an RGB(A) image."""
    rgb = img[..., :3]
    content = (rgb < thresh).any(-1)
    ys, xs = np.nonzero(content)
    return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def fig_teaser() -> None:
    """Waymo frame with our meshes (left) and the sweep in 3D (right)."""
    from PIL import Image

    folder = ROOT / "outputs" / "figures" / "waymo_header_v3"
    imgs = [
        _crop_white(np.asarray(Image.open(folder / f).convert("RGB")))
        for f in ("header_image.png", "header_sweep.png")
    ]
    aspects = [im.shape[1] / im.shape[0] for im in imgs]
    gap = 0.03
    height = DOUBLE / (sum(aspects) + gap * sum(aspects) / 2)
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE, height),
        gridspec_kw={"width_ratios": aspects, "wspace": gap},
    )
    for ax, im in zip(axes, imgs, strict=True):
        ax.imshow(im)
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, "teaser")


# ----------------------------------------------------------------- CLI

FIGURES: dict[str, Callable[[argparse.Namespace], None]] = {
    "data": lambda a: fig_data(a.frame),
    "qualitative": lambda a: fig_qualitative(a.device),
    "gates": lambda _a: fig_gates(),
    "distance": lambda _a: fig_distance(),
    "transfer": lambda _a: fig_transfer(),
    "scaling": lambda _a: fig_scaling(),
    "dropout": lambda _a: fig_dropout(),
    "teaser": lambda _a: fig_teaser(),
}


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figure", choices=[*FIGURES, "all"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--frame",
        type=int,
        default=None,
        help="BEDLAM person-00 index of the frame for the data figure",
    )
    args = ap.parse_args(argv)
    rc: Any = plt.rcParams  # the stubs type the keys as literals
    rc.update(RC)
    names = list(FIGURES) if args.figure == "all" else [args.figure]
    failed: list[str] = []
    for name in names:
        print(f"== {name}")
        try:
            FIGURES[name](args)
        except Exception:  # noqa: BLE001 - keep rendering the others
            traceback.print_exc()
            failed.append(name)
    if failed:
        print("failed:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
