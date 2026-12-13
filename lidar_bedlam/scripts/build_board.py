"""Collector for the LiDAR-BEDLAM scoreboard (the scoreboard skill, level 2).

Gathers every group of the live board from ``pocket_board`` and
``build_scoreboard`` and writes the skill's payload (its
``template/payload.md``) to ``--stage``, then runs the skill's
``render.py`` with ``board_qual.js`` (the sample cards) into ``--out``.

Table values are each run's best checkpoint (``<run>-best.json``); the
last checkpoint goes into the row details. Data files hold each row's
curves and its meshes on five fixed records (three Waymo, one SLOPER4D,
one 3DPW; ``PER_SET``), from the Helma sample dump when its fingerprint
matches, else from ``last.pt`` through ``--cache``. Confirmed results are
listed in ``.docs/scoreboard-acked.json`` as ``<run>@<best step>``.

The records are those of ``build_sample_board``: ordered by a hash of the
record key, one per sequence while the split has enough, never chosen by a
metric.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from lidar_bedlam.body.smpl import SmplModel
from lidar_bedlam.metrics.protocol import sample_metrics
from lidar_bedlam.scripts import build_scoreboard as sb
from lidar_bedlam.scripts import pocket_board as pb
from lidar_bedlam.scripts.build_sample_board import (
    SOURCES,
    _b64_mm,
    _jpeg,
    _m,
    config_of,
    dataset_indices,
    fixed_keys,
)
from lidar_bedlam.scripts.score_baselines import _select
from lidar_bedlam.train.config import (
    DEFAULT_DATA_ROOT,
    TrainConfig,
    load_config,
)
from lidar_bedlam.train.loop import (
    build_dataset,
    build_model,
    source_shards,
    tensors_only,
    to_device,
)
from lidar_bedlam.utils.showcase import MeshTable, ValIndex

CURVE_POINTS = 300  # points per loss term shipped per run
EPOCH_POINTS = 100  # step -> epoch pairs shipped per run
LOSS_WINDOW = 15  # logged rows per rolling median
SKIP_TRAIN = {"train/lr", "train/epoch"}
# checkpoint keys a current model may lack without touching the mesh
HARMLESS_MISSING = re.compile(r"^(no_points|heads\.box_head\.)")
CACHE_VERSION = 1
# five fixed records per run; Waymo gets three because it has no mesh label,
# so it is where an unrealistic body shape hides behind good joint numbers
PER_SET = {"waymo_val": 3, "sloper4d_test": 1, "threedpw_test": 1}
DATA_DIR = "lidar-bedlam-data"  # staging folder name on the compute nodes


def slug(mid: str) -> str:
    """File name of a row's data."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", mid).strip("-") + ".json"


def _median_curve(steps: list[int], vals: list[float]) -> list[list[float]]:
    y = np.asarray(vals)
    med = [
        float(np.median(y[max(0, i - LOSS_WINDOW + 1) : i + 1]))
        for i in range(len(y))
    ]
    stride = max(1, len(y) // CURVE_POINTS)
    keep = list(range(0, len(y), stride))
    if keep[-1] != len(y) - 1:
        keep.append(len(y) - 1)
    return [[steps[i], round(med[i], 5)] for i in keep]


def run_curves(root: Path, run: str) -> dict[str, Any] | None:
    """Every train-loss term (rolling median), every evaluation, and the
    step -> epoch map of one run."""
    path = root / "runs" / run / "metrics.jsonl"
    if not path.exists():
        return None
    terms: dict[str, tuple[list[int], list[float]]] = {}
    evals: dict[str, list[list[float]]] = {}
    epoch: list[list[float]] = []
    for ln in path.read_text().splitlines():
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        step = row.get("step")
        if step is None:
            continue
        for k, v in row.items():
            if (
                k.startswith("train/")
                and k not in SKIP_TRAIN
                and isinstance(v, int | float)
                and math.isfinite(v)
            ):
                s, y = terms.setdefault(k[len("train/") :], ([], []))
                s.append(int(step))
                y.append(float(v))
        if "train/epoch" in row:
            epoch.append([int(step), round(float(row["train/epoch"]), 4)])
        if any(k.startswith("val/") for k in row):
            for k, val in sb._from_metrics_line(row).items():
                if val is not None and math.isfinite(val):
                    evals.setdefault(k, []).append([int(step), round(val, 4)])
    names = sorted(terms, key=lambda n: (n != "loss", n))
    stride = max(1, len(epoch) // EPOCH_POINTS)
    return {
        "loss": {n: _median_curve(*terms[n]) for n in names},
        "eval": evals,
        "epoch": epoch[::stride] + epoch[-1:],
    }


def model_config(run_dir: Path, run: str, configs: Path) -> TrainConfig:
    """The run's own ``config.json`` (with every override it was trained
    with), or the repo config ``eval_runs.sbatch`` would use."""
    own = run_dir / "config.json"
    if own.exists():
        try:
            cfg = load_config(own)
        except (TypeError, ValueError, KeyError):
            pass
        else:
            # paths in a run's config point at the node-local staging copy
            # (/tmp/<job>.helma/lidar-bedlam-data/...): map them onto ours
            cfg.body_models = _local_path(cfg.body_models)
            for name, value in vars(cfg.model).items():
                if isinstance(value, str):
                    setattr(cfg.model, name, _local_path(value))
            return cfg
    return load_config(config_of(run, configs))


def _local_path(value: str) -> str:
    head, sep, tail = value.partition(f"/{DATA_DIR}/")
    if not sep or not head.startswith("/"):
        return value
    return str(Path(os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT)) / tail)


def _pelvis(rec: dict[str, Any], centre: np.ndarray) -> np.ndarray:
    """The label's pelvis: SMPL joint 0, on Waymo's 15 joints (index 0 is
    the nose) the hip centre as in ``metrics.protocol``, else the joint
    centre."""
    j, ok = rec["joints3d"], rec["joints3d_valid"]
    conv = rec["joint_convention"]
    if conv in ("waymo15", "1"):
        return np.asarray((j[4] + j[10]) / 2.0) if ok[4] and ok[10] else centre
    return np.asarray(j[0]) if ok[0] else centre


def shared_samples(
    configs: Path, smpl: SmplModel
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """One batch per validation set, fed to every model, and what the page
    draws for its records (crop, intrinsics, returns, label)."""
    cfg_path = config_of(sb.MAIN_RUN[0], configs)
    cfg = load_config(cfg_path)
    batches: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, Any]] = []
    for source, (name, seq_part) in SOURCES.items():
        src = next(s for s in cfg.data.val if s.name == source)
        index = ValIndex(cfg_path, source)
        keys = fixed_keys(index, seq_part, PER_SET[source])
        ds = build_dataset(src, cfg, train=False)
        idx = dataset_indices(source_shards(src), keys)
        batch = next(
            iter(
                DataLoader(Subset(ds, idx), batch_size=len(idx), shuffle=False)
            )
        )
        if [str(k) for k in batch["key"]] != keys:
            raise RuntimeError(f"{source}: dataset order does not match keys")
        batches[source] = batch
        samples = []
        for b, key in enumerate(keys):
            rec = index.row(key)
            gt_joints = rec["joints3d"][rec["joints3d_valid"]]
            centre = gt_joints.mean(0)
            pelvis = _pelvis(rec, centre)
            pts = batch["points"][b].double().numpy()
            pts = pts[batch["points_valid"][b].numpy().astype(bool)]
            gt_mesh = smpl.forward(rec["smpl"])[0] if rec["has_smpl"] else None
            kp = rec["kp2d"]
            samples.append(
                {
                    "key": key,
                    "image": _jpeg(rec["image"]),
                    "K": np.round(rec["intrinsics"], 4).tolist(),
                    "centre": np.round(centre, 4).tolist(),
                    "pelvis": np.round(pelvis - centre, 4).tolist(),
                    "points": _b64_mm(pts, centre)[0],
                    "n_points": len(pts),
                    "gt_mesh": _b64_mm(gt_mesh, centre)[0]
                    if gt_mesh is not None
                    else None,
                    "gt_joints": _b64_mm(gt_joints, centre)[0],
                    "kp2d": np.round(kp[kp[:, 2] > 0, :2], 1).tolist(),
                }
            )
        sources.append({"id": source, "name": name, "samples": samples})
    return batches, sources


def _records(
    pred: dict[str, Any],
    batch: dict[str, Any],
    samples: list[dict[str, Any]],
    rows: list[int],
    smpl: SmplModel,
) -> list[dict[str, Any] | None]:
    """Mesh and errors per record; ``None`` where the method has none."""
    ms = sample_metrics(pred, _select(batch, rows), smpl)
    verts = pred["vertices"].double().cpu().numpy()
    out: list[dict[str, Any] | None] = [None] * len(samples)
    for j, b in enumerate(rows):
        enc, clipped = _b64_mm(verts[j], np.array(samples[b]["centre"]))
        out[b] = {
            "verts": enc,
            "m": _m(ms[j]),
            "depth_m": round(float(ms[j].gt_depth_m), 1),
            "clipped": clipped,
        }
    return out


@torch.no_grad()
def run_meshes(
    run_dir: Path,
    run: str,
    configs: Path,
    batches: dict[str, dict[str, Any]],
    sources: list[dict[str, Any]],
    smpl: SmplModel,
    dev: torch.device,
) -> dict[str, Any]:
    """The run's mesh and errors on every fixed record, from ``last.pt``
    and ``config.json`` in ``run_dir``."""
    model = build_model(model_config(run_dir, run, configs)).to(dev)
    state = torch.load(
        run_dir / "last.pt", map_location=dev, weights_only=False
    )
    lack, extra = model.load_state_dict(state["model"], strict=False)
    if extra:
        raise RuntimeError(f"unexpected checkpoint keys {list(extra)[:4]}")
    bad = [k for k in lack if not HARMLESS_MISSING.match(k)]
    if bad:
        raise RuntimeError(f"checkpoint lacks {len(bad)} keys, e.g. {bad[0]}")
    model.eval()
    q: dict[str, list[dict[str, Any] | None]] = {}
    for src in sources:
        batch = batches[src["id"]]
        pred = model(tensors_only(to_device(batch, dev)))
        n = len(src["samples"])
        q[src["id"]] = _records(
            pred, batch, src["samples"], list(range(n)), smpl
        )
    del model
    torch.cuda.empty_cache()
    return q


def static_meshes(
    folder: str,
    baselines: Path,
    batches: dict[str, dict[str, Any]],
    sources: list[dict[str, Any]],
    smpl: SmplModel,
) -> dict[str, Any] | None:
    """A published pipeline's meshes from its prediction tables."""
    q: dict[str, list[dict[str, Any] | None]] = {}
    for src in sources:
        path = baselines / folder / f"{src['id']}.npz"
        if not path.exists():
            continue
        batch = batches[src["id"]]
        keys = [str(k) for k in batch["key"]]
        pred, rows = MeshTable(path).batch(keys, smpl)
        if rows:
            q[src["id"]] = _records(pred, batch, src["samples"], rows, smpl)
    return q or None


def _fingerprint(sources: list[dict[str, Any]]) -> str:
    keys = [s["key"] for src in sources for s in src["samples"]]
    raw = json.dumps([CACHE_VERSION, keys]).encode()
    return hashlib.sha1(raw).hexdigest()[:12]


def cached_meshes(
    run: str,
    cache: Path,
    fp: str,
    compute: bool,
    args: tuple[Any, ...],
) -> dict[str, Any]:
    """``{"q": ...}`` or ``{"note": why not}``.

    First the dump the eval job writes on Helma (``eval/<run>-samples.json``,
    see ``dump_samples.py``), so no checkpoint has to travel; else a local
    checkpoint in ``ckpt/<run>/``, cached per checkpoint.
    """
    root = args[0]
    dump = root / "eval" / f"{run}-samples.json"
    if dump.exists():
        d = json.loads(dump.read_text())
        if d.get("fp") == fp:
            return {k: d[k] for k in ("q", "note") if k in d}
    ckpt = root / "ckpt" / run / "last.pt"
    if not ckpt.exists():
        return {"note": "no samples yet: the next eval on Helma writes them"}
    st = ckpt.stat()
    tag = [fp, st.st_size, int(st.st_mtime)]
    path = cache / f"{run}.json"
    if path.exists():
        hit = json.loads(path.read_text())
        if hit.get("tag") == tag:
            return {k: v for k, v in hit.items() if k != "tag"}
    if not compute:
        return {"note": "meshes not computed yet (built with --no-meshes)"}
    try:
        out: dict[str, Any] = {
            "q": run_meshes(root / "ckpt" / run, run, *args[1:])
        }
    except Exception as e:  # noqa: BLE001 - one broken run must not stop the page
        out = {"note": f"model could not be rebuilt: {e}"[:300]}
    sys.stdout.write(f"meshes {run}: {'ok' if 'q' in out else out['note']}\n")
    if "q" in out:  # a failure is retried next build, it may be our bug
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**out, "tag": tag}, separators=(",", ":")))
    return out


# published rows -> their entry in the paper's bibliography
BIB_KEYS = {
    "HMR2.0 (4D Humans)": "goel2023humans4d",
    "TokenHMR": "dwivedi2024tokenhmr",
    "CameraHMR": "patel2025camerahmr",
    "PromptHMR": "wang2025prompthmr",
    "SAM 3D Body (DINOv3-H+)": "sam3dbody2025",
    "LiDAR-HMR": "fan2025lidarhmr",
    "Human3R": "chen2025human3r",
    "LiDARCap (SLOPER4D-trained)": "li2022lidarcap",
}


def bib_entries(path: Path) -> dict[str, str]:
    """BibTeX entries by key, verbatim, from a .bib file."""
    if not path.exists():
        return {}
    text = path.read_text()
    out: dict[str, str] = {}
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", text):
        depth, i = 0, text.index("{", m.start())
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                out[m.group(1)] = text[m.start() : j + 1]
                break
    return out


def short_name(label: str, entry: str | None) -> str:
    """Method name and year: ``SAM 3D Body (DINOv3-H+)`` -> ``SAM 3D Body
    2025``; the parenthesis moves to the expanded row."""
    head = label.split(" (")[0].strip()
    year = re.search(r"\byear\s*=\s*[{\"]?(\d{4})", entry or "")
    return f"{head} {year.group(1)}" if year else head


TREND_STEPS = 5  # evaluations looked back over for the trend mark


def trends(curves: dict[str, Any] | None) -> dict[str, str]:
    """Per table key, whether the metric kept improving over the last
    ``TREND_STEPS`` evaluations: ``u`` improved at 4-5 of them, ``s`` at
    2-3, ``d`` at 0-1 (lower is better except for mAP)."""
    out: dict[str, str] = {}
    for k, pts in (curves or {}).get("eval", {}).items():
        ys = [y for _, y in pts[-TREND_STEPS - 1 :]]
        if len(ys) < TREND_STEPS + 1:
            continue
        hi = k[2:] in sb.HIGHER_IS_BETTER
        better = sum(
            (b > a) if hi else (b < a)
            for a, b in zip(ys, ys[1:], strict=False)
        )
        out[k] = "u" if better >= 4 else "s" if better >= 2 else "d"
    return out


def best_values(
    root: Path, runs: list[str]
) -> tuple[dict[str, float | None], int] | None:
    """Values of the runs' best checkpoints (mean over seeds) and the first
    run's best step, or None when no run has a best-checkpoint eval yet."""
    found = []
    step = -1
    for run in runs:
        ev = root / "eval" / f"{run}-best.json"
        if ev.exists():
            payload = json.loads(ev.read_text())
            found.append(sb._from_results(payload["results"]))
            if step < 0:
                step = int(payload.get("step", -1))
    if not found:
        return None
    return sb.average(found), step


SOURCE_NAMES = {
    "waymo": "Waymo",
    "sloper4d": "SLOPER4D",
    "threedpw": "3DPW",
    "synth": "BEDLAM synthetic",
    "lidarhuman26m": "LiDARHuman26M",
}


def samples_per_epoch(root: Path, run: str, batch: int) -> str:
    """Training samples in one epoch (one pass over every training
    record), from the run's logged step -> epoch ratio: the trainer rounds
    steps per epoch up, so the count is exact to within one batch."""
    path = root / "runs" / run / "metrics.jsonl"
    if not path.exists():
        return ""
    step = epoch = 0.0
    for ln in path.read_text().splitlines():
        try:
            row = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if row.get("train/epoch") and row.get("step"):
            step, epoch = float(row["step"]), float(row["train/epoch"])
    if epoch <= 0:
        return ""
    steps = round(step / epoch)
    return f"{steps * batch:,} samples per epoch ({steps:,} steps × {batch:,})"


def run_notes(root: Path, run: str, configs: Path) -> str:
    """What sets the run apart: its training data mix (share of every
    batch), plus warm start and modality dropout when it uses them."""
    try:
        cfg = model_config(root / "ckpt" / run, run, configs)
    except (OSError, TypeError, ValueError, KeyError):
        return ""
    total = sum(s.weight for s in cfg.data.train) or 1.0
    mix = " · ".join(
        f"{SOURCE_NAMES.get(s.name, s.name)} {100 * s.weight / total:.0f}%"
        + (f" ({s.max_shards} shards)" if s.max_shards else "")
        for s in cfg.data.train
    )
    out = [f"Data: {mix}"]
    per_epoch = samples_per_epoch(root, run, cfg.optim.batch_size)
    if per_epoch:
        out.append(per_epoch)
    if cfg.init_from:
        out.append(f"warm start from {Path(cfg.init_from).parent.name}")
    if cfg.data.drop_image_p or cfg.data.drop_points_p:
        out.append(
            f"drops image {cfg.data.drop_image_p:.0%} / points "
            f"{cfg.data.drop_points_p:.0%} of samples"
        )
    if cfg.model.gate_mode != "learned":
        out.append(f"gate {cfg.model.gate_mode}")
    return ". ".join(out)


def last_step(root: Path, run: str) -> int | None:
    """Step of the run's last-checkpoint eval, if there is one."""
    ev = root / "eval" / f"{run}-last.json"
    return (
        int(json.loads(ev.read_text()).get("step", -1))
        if ev.exists()
        else None
    )


def _num(v: Any) -> float | None:
    return (
        round(float(v), 4)
        if v is not None and math.isfinite(float(v))
        else None
    )


def short_id(r: dict[str, Any]) -> str:
    """Published rows: method plus year; our rows: the run name without its
    series letter and seed suffix."""
    if r["kind"] == "static":
        return str(r.get("short") or r["label"])
    run = str(r.get("run") or r["label"])
    return re.sub(r"-\d{3}$", "", re.sub(r"^[a-z]-", "", run))


ACK_KEY = (
    "{run}@{step}"  # a result counts as confirmed per run and checkpoint step
)
PRESETS = [
    {
        "name": "Pose",
        "cols": ["mpjpe", "pa_mpjpe", "pve"],
        "compact": "mpjpe",
        "eval": ["mpjpe", "pa_mpjpe", "pve"],
        "terms": [
            "loss",
            "joints3d",
            "body_pose",
            "global_orient",
            "betas",
            "kp2d",
        ],
        "ov": {"gt": True, "lidar": False, "cone": False},
    },
    {
        "name": "Placement",
        "cols": ["abs_mpjpe", "transl_err_m"],
        "compact": "transl_err_m",
        "eval": ["abs_mpjpe", "transl_err_m"],
        "terms": ["loss", "transl", "box3d"],
    },
    {
        "name": "Detection",
        "cols": ["map", "transl_err_m"],
        "compact": "map",
        "eval": ["map"],
        "terms": ["loss", "box3d", "box_conf"],
    },
]
DIGITS = {"transl_err_m": 3, "map": 2}


def payload(
    root: Path,
    baselines: Path,
    configs: Path,
    stamp: str,
    squeue: Path | None,
    acked: set[str],
    bib: Path = Path(".docs/latex-draft/refs.bib"),
) -> tuple[dict[str, Any], dict[str, str]]:
    """The scoreboard skill's payload (its template/payload.md) and, per
    data file, the model id whose curves and meshes it holds."""
    entries = bib_entries(bib)
    data = pb.page_data(root, baselines, stamp, squeue, configs)
    static = {label: folder for folder, label, _ in sb.STATIC_ROWS}
    runs_of = {label: runs for g in sb.GROUPS for label, runs in g.rows}
    files: dict[str, str] = {}
    groups = []
    for gi, g in enumerate(data["groups"]):
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for r in g["rows"]:
            ours = r["kind"] == "ours"
            mid = (
                r["run"]
                if ours and r["run"]
                else (r["label"] if r["label"] in static else None)
            )
            rid = str(mid or r["label"])
            if rid in seen:
                continue
            seen.add(rid)
            entry = None if ours else entries.get(BIB_KEYS.get(r["label"], ""))
            if not ours:
                r["short"] = short_name(r["label"], entry)
            values = {k: _num(v) for k, v in r["v"].items()}
            notes = (
                run_notes(root, r["run"], configs)
                if ours and r["run"]
                else r["footnote"]
            )
            details = {"notes": notes} if notes else {}
            ckpt = None
            if ours and r["run"]:
                best = best_values(root, runs_of.get(r["label"], [r["run"]]))
                if best:
                    values = {k: _num(v) for k, v in best[0].items()}
                    ckpt = {"step": best[1], "of": last_step(root, r["run"])}
                else:
                    details["checkpoint"] = (
                        "last (no best-checkpoint eval yet)"
                    )
            name = slug(mid) if mid else None
            if name:
                files[name] = str(mid)
            tags = (
                []
                if r["labels"] is None
                else (["✗ kp"] if r["labels"] == "" else ["✓ " + r["labels"]])
            )
            step = ckpt["step"] if ckpt else None
            rows.append(
                {
                    "id": rid,
                    "short": short_id(r),
                    "label": r["label"].replace("ours · ", ""),
                    "kind": "ours" if ours else "ref",
                    "v": values,
                    "tr": trends(run_curves(root, r["run"]))
                    if ours and r["run"]
                    else {},
                    "new": ours
                    and bool(r["run"])
                    and ACK_KEY.format(run=rid, step=step) not in acked,
                    "file": name,
                    "details": details,
                    "ckpt": ckpt,
                    "bib": entry,
                    "tags": tags,
                }
            )
        base = None
        if gi == 0:
            refs = [
                x
                for x in rows
                if x["kind"] == "ref" and x["v"].get("W_mpjpe") is not None
            ]
            base = (
                min(refs, key=lambda x: x["v"]["W_mpjpe"])["id"]
                if refs
                else None
            )
        groups.append(
            {
                "title": g["title"],
                "desc": g["desc"],
                "colours": "both" if base else "rank",
                "baseline": base,
                "rows": rows,
            }
        )
    live = data["live"] or []
    queue = (
        {
            "jobs": [
                {
                    "name": j["name"],
                    "state": "PENDING" if j.get("queued") else "RUNNING",
                    "elapsed": j.get("eta", ""),
                    "note": f"{j.get('step', 0):,} / {j.get('target', 0):,} {j.get('kind', '')}",
                }
                for j in live
            ]
        }
        if data["queue_known"]
        else None
    )
    return {
        "title": "LiDAR-BEDLAM",
        "slug": "lidar-bedlam",
        "stamp": stamp,
        "units": "mm, transl in m",
        "headline": "mpjpe",
        "x": "step",
        "metrics": [
            {**m, "digits": DIGITS.get(m["key"], 1)} for m in data["metrics"]
        ],
        "splits": [
            {"tag": s["tag"], "short": s["short"]} for s in data["splits"]
        ],
        "terms": [],
        "compact": {
            "eval": ["mpjpe", "transl_err_m", "map"],
            "terms": ["loss"],
        },
        "presets": PRESETS,
        "filters": [{"key": "hideRef", "label": "hide published pipelines"}],
        "qualitative": True,
        "overlays": [
            {"key": "gt", "label": "ground truth"},
            {"key": "lidar", "label": "LiDAR returns"},
            {"key": "cone", "label": "camera cone and rays"},
        ],
        "queue": queue,
        "groups": groups,
    }, files


TEMPLATE = Path.home() / ".claude-skills/skills/scoreboard/template/render.py"
QUAL_JS = Path(__file__).with_name("board_qual.js")


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("outputs/helma"))
    ap.add_argument(
        "--baselines", type=Path, default=Path("outputs/baselines")
    )
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument("--squeue-file", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path("outputs/board/cache"))
    ap.add_argument(
        "--acked", type=Path, default=Path(".docs/scoreboard-acked.json")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--no-meshes",
        action="store_true",
        help="use cached meshes only, never run a model",
    )
    ap.add_argument(
        "--stamp", default=datetime.now().strftime("%Y-%m-%d %H:%M")
    )
    ap.add_argument(
        "--stage",
        type=Path,
        default=Path("outputs/board/payload"),
        help="payload and data files",
    )
    ap.add_argument(
        "--template",
        type=Path,
        default=TEMPLATE,
        help="the scoreboard skill's render.py",
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/board/site"))
    args = ap.parse_args(argv)

    acked = (
        set(json.loads(args.acked.read_text()))
        if args.acked.exists()
        else set()
    )
    data, files = payload(
        args.root,
        args.baselines,
        args.configs,
        args.stamp,
        args.squeue_file,
        acked,
    )
    smpl = SmplModel(
        Path(load_config(config_of(sb.MAIN_RUN[0], args.configs)).body_models)
    )
    batches, sources = shared_samples(args.configs, smpl)
    fp = _fingerprint(sources)
    dev = torch.device(args.device)
    static = {label: folder for folder, label, _ in sb.STATIC_ROWS}
    ours = {
        r["file"]
        for g in data["groups"]
        for r in g["rows"]
        if r["kind"] == "ours" and r["file"]
    }

    stage = args.stage / "data"
    stage.mkdir(parents=True, exist_ok=True)
    terms: set[str] = set()
    for name, mid in sorted(files.items()):
        row: dict[str, Any]
        if name in ours:
            row = {"curves": run_curves(args.root, mid)}
            if row["curves"]:
                terms.update(row["curves"]["loss"])
            row |= cached_meshes(
                mid,
                args.cache,
                fp,
                not args.no_meshes,
                (args.root, args.configs, batches, sources, smpl, dev),
            )
        else:
            q = static_meshes(
                static[mid], args.baselines, batches, sources, smpl
            )
            row = {"q": q} if q else {"note": "no prediction table"}
        (stage / name).write_text(json.dumps(row, separators=(",", ":")))
    faces = base64.b64encode(np.asarray(smpl.faces, dtype="<i2").tobytes())
    (stage / "shared.json").write_text(
        json.dumps(
            {"sources": sources, "faces": faces.decode()},
            separators=(",", ":"),
        )
    )
    data["terms"] = sorted(terms, key=lambda n: (n != "loss", n))
    (args.stage / "payload.json").write_text(
        json.dumps(data, separators=(",", ":"))
    )
    cmd = [
        sys.executable,
        str(args.template),
        str(args.stage / "payload.json"),
        "--data",
        str(stage),
        "--out",
        str(args.out),
        "--qual-js",
        str(QUAL_JS),
    ]
    return subprocess.run(cmd, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
