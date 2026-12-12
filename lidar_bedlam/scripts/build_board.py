"""The whole scoreboard in two tabs: numbers with training curves, numbers
with samples.

Every group of the live board, in its own look: rows, values, ranks and
stylesheet come from ``pocket_board`` and ``build_scoreboard``, so every
number matches the hourly page. A clicked row opens in place, and what it
opens depends on the tab:

- **Quantitative**: every logged train-loss term of the run (rolling
  median, one small panel each) and every in-training evaluation, one panel
  per validation set and eval param, with the best published pipeline as a
  dashed line at its table value. Checkboxes in the header switch terms and
  params for every open row; the x axis is steps or epochs.
- **Qualitative**: five fixed records (three Waymo, one SLOPER4D, one
  3DPW; ``PER_SET``), drawn
  as the crop with the run's mesh projected through its intrinsics and as a
  rotatable 3D view of the LiDAR returns, the mesh and the label, with the
  run's errors on each record. At most three rows are open at once (each
  open row holds five WebGL scenes, a browser allows about sixteen).

The records are those of ``build_sample_board``: ordered by a hash of the
record key, one per sequence while the split has enough, never chosen by a
metric. Meshes come from each run's ``last.pt``, the checkpoint the table
scores, built from the run's own ``config.json``.

Output is a folder: ``index.html`` plus ``data/<run>.json`` per row and
``data/shared.json`` (images, points, labels, faces), fetched when a row is
opened, so the page stays small whatever the number of runs. Publish the
folder from files. Meshes are cached per checkpoint in ``--cache``; only new
or changed checkpoints go through the model.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import re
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
    PLOTLY,
    SOURCES,
    _b64_mm,
    _jpeg,
    _m,
    config_of,
    dataset_indices,
    fixed_keys,
    pocket_assets,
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
        better = sum((b > a) if hi else (b < a) for a, b in zip(ys, ys[1:], strict=False))
        out[k] = "u" if better >= 4 else "s" if better >= 2 else "d"
    return out


def board_data(
    root: Path,
    baselines: Path,
    configs: Path,
    stamp: str,
    squeue: Path | None,
    bib: Path = Path(".docs/latex-draft/refs.bib"),
) -> dict[str, Any]:
    """The live board's data with a data file per drawable row, and for a
    published row its short name and BibTeX entry."""
    entries = bib_entries(bib)
    data = pb.page_data(root, baselines, stamp, squeue, configs)
    data.pop("curves", None)  # the per-row files carry full curves
    static = {label: folder for folder, label, _ in sb.STATIC_ROWS}
    best: dict[str, float] = {}
    for g in data["groups"]:
        for r in g["rows"]:
            if r["kind"] == "ours" and r["run"]:
                r["mid"] = r["run"]
                r["tr"] = trends(run_curves(root, r["run"]))
            elif r["label"] in static:
                r["mid"] = r["label"]
            else:
                r["mid"] = None
            r["file"] = slug(r["mid"]) if r["mid"] else None
            if r["kind"] == "static":
                entry = entries.get(BIB_KEYS.get(r["label"], ""))
                r["bib"] = entry
                r["short"] = short_name(r["label"], entry)
            if r["kind"] == "static":
                for k, v in r["v"].items():
                    if v is None:
                        continue
                    hi = k[2:] in sb.HIGHER_IS_BETTER
                    if k not in best or (v > best[k] if hi else v < best[k]):
                        best[k] = v
    data["best_static"] = best
    return data


def page(data: dict[str, Any]) -> str:
    """index.html."""
    link, pocket_css = pocket_assets()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LiDAR-BEDLAM Scoreboard</title>
<meta name="claude:search" content="A scoreboard of human pose and shape estimation from camera and LiDAR: every training run as a table row with its evaluation numbers, grouped into main runs and ablations. Two tabs: clicking a row opens its training curves (loss terms and validation metrics over steps or epochs) or its predictions on fixed validation records as image overlays and rotatable 3D meshes with LiDAR point clouds. Resembles a machine-learning experiment dashboard or leaderboard.">
{link}
<style>{pocket_css}{STYLE}</style>
</head><body>
<header class="bar">
  <div class="r1">
    <time class="when" id="stamp"></time>
    <h1>LiDAR-BEDLAM</h1>
    <div class="acts">
      <button type="button" id="gear" aria-label="settings" title="settings [8]" aria-keyshortcuts="8" aria-expanded="false" aria-controls="settings">⚙</button>
      <button type="button" id="theme" aria-label="switch light or dark mode"></button>
      <button type="button" id="dl" aria-label="download as one HTML file" title="download as one HTML file [0]" aria-keyshortcuts="0">⤓</button>
    </div>
  </div>
  <div class="panel" id="settings" hidden>
    <div class="pset"><span class="lab">preset <span class="mod" id="mod"></span></span><div class="presets" id="presets"></div></div>
    <fieldset class="cl"><legend>table values</legend>
      <div class="prow"><span class="lab">narrow: one metric</span><span class="radios" id="metric"></span></div>
      <div class="prow"><span class="lab">full width: metrics</span><span class="boxes" id="cols"></span></div>
      <div class="prow"><span class="lab">rows</span><span class="boxes"><label><input type="checkbox" id="hideStatic">hide published pipelines</label><label><input type="checkbox" id="hideRetrain">hide rows to retrain</label></span></div>
    </fieldset>
    <fieldset class="cl"><legend>training curves · quantitative</legend>
      <div class="prow"><span class="lab">x axis</span><span class="radios" id="xaxis"></span></div>
      <div class="prow"><span class="lab">eval params</span><span class="boxes" id="params"></span></div>
      <div class="prow"><span class="lab">loss terms</span><span class="boxes" id="terms"></span></div>
    </fieldset>
    <fieldset class="cl"><legend>samples · qualitative</legend>
      <div class="prow"><span class="lab">overlays</span><span class="boxes"><label><input type="checkbox" id="gt"><i class="sw" style="background:var(--gtc)"></i>ground truth</label><label><input type="checkbox" id="lidar"><i class="sw" style="background:var(--lidar)"></i>LiDAR returns</label><label><input type="checkbox" id="cone"><i class="sw" style="background:var(--muted)"></i>camera cone and rays</label></span></div>
    </fieldset>
    <div class="pcopy"><button type="button" id="copy">copy current settings</button><span id="copied" aria-live="polite"></span></div>
    <textarea id="copyText" readonly hidden aria-label="current settings"></textarea>
  </div>
  <div class="tabs" role="tablist" aria-label="view">
    <button role="tab" id="tab-quant" data-tab="quant" title="table with quantitative results [1]" aria-keyshortcuts="1">Quantitative</button>
    <button role="tab" id="tab-qual" data-tab="qual" title="table with qualitative results [2]" aria-keyshortcuts="2">Qualitative</button>
  </div>
</header>
<main>
<div class="queue" id="queue"></div>
<div class="legend" id="unit"></div>
<div class="legend" id="trendKey"></div>
<div id="groups"></div>
<section class="cmp" id="cmp" aria-live="polite"></section>
<details class="grp" id="sched"><summary>Retraining schedule<span class="n" id="schedN"></span></summary><div class="wrap"><table class="sched"><tbody id="schedBody"></tbody></table></div></details>
<details class="grp"><summary><span class="t">Notes</span></summary><div class="notes">
<p><b>Training curves</b> are read from each run's <code>metrics.jsonl</code>: train-loss terms as a rolling median over {LOSS_WINDOW} logged rows, evaluations at every validation pass. The trainer logs no validation loss; the validation metrics are the held-out signal. The dashed line is the best published pipeline at its table value.</p>
<p><b>Samples</b> are the same five records on every build (three Waymo, one SLOPER4D, one 3DPW), picked by a hash of the record key, one per sequence, never by a metric. Each crop is stored once and every run's mesh is projected onto it. Meshes come from each run's <code>last.pt</code>, built from its own <code>config.json</code>; the grey returns are exactly those the model was given. 3DPW has no LiDAR sensor, its returns are simulated on the label mesh. Waymo labels are 3D keypoints: no label mesh, no PVE, so Waymo is where an unrealistic body shape can hide behind good joint numbers.</p>
</div></details>
</main>
<script src="{PLOTLY}"></script>
<script type="application/json" id="payload">{blob}</script>
<script>{SCRIPT}</script>
</body></html>
"""


STYLE = """
:root{--s1:#2a78d6;--gtc:#1A2421;--lidar:#8A938F}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--s1:#3987e5;--gtc:#E7ECE9;--lidar:#7E8A85}}
:root[data-theme="dark"]{--s1:#3987e5;--gtc:#E7ECE9;--lidar:#7E8A85}
/* terminal ledger: one family, two weights, four sizes, square corners */
body,h1,h3,.card h3,td,td.name,th,details.grp>summary,details.grp>summary .t small,tr.xp>td,tr.card td,table.sched td,.notes,button,input,textarea{font-family:"IBM Plex Mono",ui-monospace,monospace!important}
body{font-size:13px}
*{border-radius:0!important}
h1{font-size:18px!important;font-weight:600;letter-spacing:.14em;text-transform:uppercase}
details.grp>summary{font-size:15px;font-weight:600}
details.grp>summary .t small,.desc,.legend,.fn,.why,.card .meta,.notes{font-size:12px!important}
td,td.name,body.wide td.name{font-size:13px}
th,body.wide th{font-size:12px;letter-spacing:.04em}
td.name small{font-size:12px}
.tag{font-size:12px;padding:0 4px}
.dot{border-radius:50%!important}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px}
#unit .lk,#trendKey .lk{color:var(--muted)}#unit .ml,#trendKey .ml{color:var(--ink);white-space:pre-wrap}
.legend.gk{padding:0 12px 6px}
details.grp{overflow:clip;scroll-margin-top:var(--hdr,80px)}
.xbox>.pane{min-width:0;display:grid;gap:6px}
.xbox>.pane[hidden]{display:none}
kbd.gkey{font:inherit;font-size:11px;color:var(--muted);border:1px solid var(--rule);padding:0 4px;margin-right:2px;text-transform:lowercase}
.drawhere{border:1px solid var(--rule);background:var(--ground);color:var(--ink);font:inherit;padding:2px 8px;cursor:pointer}
details.grp>summary{position:sticky;top:var(--hdr,80px);z-index:4}
details.grp .wrap{overflow-x:clip}
body.scroll details.grp .wrap{overflow-x:auto}
details.grp thead{position:sticky;top:calc(var(--hdr,80px) + var(--sum,40px));z-index:3}
details.grp thead th{background:var(--panel)}
/* the frozen bar: title row, then the two tabs across the full width */
header.bar{position:sticky;top:0;z-index:10;margin-inline:-12px;background:var(--panel);border-bottom:1px solid var(--rule);box-shadow:0 1px 6px rgba(0,0,0,.06)}
.r1{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;padding:3px 14px}
.r1 h1{font-size:1.35rem;text-align:center;margin:0}
.when{font-size:.72rem;letter-spacing:.06em;color:var(--muted);font-family:"IBM Plex Mono",monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.acts{display:flex;gap:6px;justify-content:flex-end}
.acts button{border:1px solid var(--rule);background:var(--ground);color:var(--ink);border-radius:8px;padding:0;font:inherit;font-size:1.05rem;line-height:1;cursor:pointer;width:30px;height:30px;display:grid;place-items:center;white-space:nowrap}
.acts button:disabled{opacity:.6;cursor:progress}
.acts button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tabs{display:grid;grid-template-columns:1fr 1fr}
.tabs button{border:0;background:var(--chip);color:var(--muted);padding:4px 8px 3px;font:inherit;font-size:15px;font-weight:600;letter-spacing:.14em;text-transform:uppercase;cursor:pointer;min-height:30px;color:transparent;text-shadow:0 0 1.4px var(--muted)}
.tabs button:hover{color:var(--muted);text-shadow:none}
/* one fine outline around the title and the active tab: open between them, closed over the inactive tab */
.r1{box-shadow:inset 1px 0 0 var(--ink),inset -1px 0 0 var(--ink),inset 0 1px 0 var(--ink)}
.tabs button[aria-selected="false"]{box-shadow:inset 0 1px 0 var(--ink)}
.tabs button[aria-selected="true"]{box-shadow:inset 1px 0 0 var(--ink),inset -1px 0 0 var(--ink),inset 0 -1px 0 var(--ink)}
.tabs button[aria-selected="true"]{color:var(--ink);background:var(--panel);text-shadow:none}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-3px}
.r1{position:relative}
header.bar{position:sticky}
.panel{position:absolute;right:8px;top:38px;z-index:20;width:min(500px,calc(100vw - 16px));max-height:calc(100vh - 70px);overflow:auto;background:var(--panel);border:1px solid var(--ink);box-shadow:4px 4px 0 var(--rule);padding:10px 12px;display:grid;gap:10px;font-size:12px}
.panel[hidden]{display:none}
.panel .lab{color:var(--muted);min-width:9em;display:inline-block}
.pset{display:grid;gap:4px}
.prow{display:flex;gap:6px 10px;flex-wrap:wrap;align-items:baseline}
.presets{display:grid;grid-template-columns:repeat(5,auto);gap:4px}
.presets button{white-space:nowrap;padding:3px 4px}
.presets button,.pcopy button,.radios button{border:1px solid var(--rule);background:var(--ground);color:var(--ink);padding:3px 8px;font-size:12px;cursor:pointer;min-height:28px}
.presets button[aria-pressed="true"],.radios button[aria-pressed="true"]{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
.presets button:focus-visible,.pcopy button:focus-visible,.radios button:focus-visible,.panel input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.mod{color:var(--y-ink)}
.tr{color:var(--ink);margin-right:3px;font-weight:600}
.cl{border:1px solid var(--rule);margin:0;padding:6px 8px 8px;display:grid;gap:6px}
.cl legend{padding:0 4px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;font-size:12px}
.radios,.boxes{display:flex;flex-wrap:wrap;gap:3px 10px;flex:1 1 220px}
.boxes label{display:flex;gap:5px;align-items:center;cursor:pointer;white-space:nowrap}
.pcopy{display:flex;gap:8px;align-items:center;border-top:1px solid var(--rule);padding-top:8px}
#copied{color:var(--muted)}
#copyText{width:100%;min-height:90px;font-size:12px;background:var(--ground);color:var(--ink);border:1px solid var(--rule)}
th .met{display:block;font-weight:400;color:var(--muted);letter-spacing:.02em;text-transform:none}
.s2{--c:var(--s2)}.s3{--c:var(--s3)}.s1{--c:var(--s1)}
:root{--s2:#eb6834;--s3:#1baf7a}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--s2:#d95926;--s3:#199e70}}
:root[data-theme="dark"]{--s2:#d95926;--s3:#199e70}
th.swh,td.swc{width:64px;text-align:center!important;padding-inline:4px}
body.wide th.swh,body.wide td.swc{width:58px}
.tog{appearance:none;-webkit-appearance:none;width:38px;height:22px;border-radius:11px!important;background:var(--rule);position:relative;cursor:pointer;margin:0;vertical-align:middle;transition:background .15s;flex:none}
.tog::after{content:"";position:absolute;top:2px;left:2px;width:18px;height:18px;border-radius:50%!important;background:#fff;box-shadow:0 1px 2px rgba(0,0,0,.35);transition:left .15s}
.tog:checked{background:var(--c,var(--accent))}.tog:checked::after{left:18px}
.tog:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (prefers-reduced-motion: reduce){.tog,.tog::after{transition:none}}
.cmp{background:var(--panel);border:1px solid var(--rule);padding:10px 12px;display:grid;gap:8px;container-type:inline-size}
.chead{display:flex;gap:6px 10px;align-items:center;flex-wrap:wrap}
.chead h2{margin:0;font-size:15px;font-weight:600;text-transform:uppercase;letter-spacing:.08em}
.cchip{display:inline-flex;gap:6px;align-items:center;border:1px solid var(--c);background:var(--ground);color:var(--ink);padding:3px 8px;font-size:12px;cursor:pointer;min-height:28px}
.cchip:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.cmp .dot,.card .dot{display:inline-block;width:9px;height:9px;background:var(--c);margin-right:5px;vertical-align:0}
table.cv td.name{box-shadow:inset 4px 0 0 var(--c)}
table.cv td.best,body .card table.mt td.best{font-weight:600}
@container (max-width:820px){.cmp .xgrid{grid-template-columns:minmax(0,1fr)}}
/* groups read as separate tables: space between, a header strip each */
#groups{display:grid;gap:22px}
details.grp{border:1px solid var(--muted)}
details.grp>summary{background:var(--chip);padding:9px 12px}
details.grp[open]>summary{border-bottom:1px solid var(--muted);margin-bottom:6px}
details.grp>summary .t{text-transform:uppercase;letter-spacing:.06em}
details.grp>summary .t small{text-transform:none;letter-spacing:0}
.arr{color:var(--accent);font-weight:600}
.xfoot{display:flex;gap:10px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;border-top:1px dashed var(--rule);padding-top:6px}
.xfoot .about{flex:1 1 260px;color:var(--muted);font-size:12px}
.xfoot .about b{color:var(--ink);font-weight:600}
.cite{border:1px solid var(--rule);background:var(--panel);color:var(--ink);padding:3px 8px;font-size:12px;cursor:pointer;display:inline-flex;gap:6px;align-items:center;min-height:28px}
.cite svg{width:14px;height:14px;fill:currentColor}
.cite:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
pre.bib{margin:0;flex:1 1 100%;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;background:var(--panel);border:1px solid var(--rule);padding:6px 8px}
@media (max-width:560px){.r1{grid-template-columns:minmax(0,1fr) auto;grid-template-areas:"h a" "w w"}.r1 h1{grid-area:h;text-align:left;font-size:1.15rem}.acts{grid-area:a}.when{grid-area:w}.acts button{width:30px;height:30px}}
.ctl{display:none;gap:6px 14px;flex-wrap:wrap;align-items:center;font-size:.76rem;color:var(--muted)}
body.t-quant #ctl-quant,body.t-qual #ctl-qual{display:flex}
.ctl label{display:flex;gap:5px;align-items:center;cursor:pointer;white-space:nowrap}
.checks{display:flex;flex-wrap:wrap;gap:2px 10px;border:0;margin:0;padding:0;align-items:center}
.checks legend{float:left;margin-right:6px;padding:0;font-size:.62rem;letter-spacing:.08em;text-transform:uppercase;font-weight:600}
.checks input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
body.wide .seg.mini-seg{display:flex}
.mini-seg button{padding:3px 10px;font-size:.74rem}
.hint{font-size:.7rem}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px}
tr.row:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
tr.row.open td.name{box-shadow:inset 4px 0 0 var(--accent)}
tr.xp>td{background:var(--ground)!important;white-space:normal;padding:8px 10px 12px;text-align:left;font-family:"IBM Plex Sans",system-ui,sans-serif;font-size:.78rem}
.xbox{container-type:inline-size;display:grid;gap:6px}
.xgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);gap:8px 12px}
@container (max-width:820px){.xgrid{grid-template-columns:minmax(0,1fr)}}
.ph{font-size:.62rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-bottom:2px}
.plot{min-width:0;background:var(--panel);border:1px solid var(--rule);border-radius:8px}
.plot.evalf{height:330px}
.empty{display:grid;place-items:center;color:var(--muted);font-size:.78rem;height:100%;min-height:60px}
.cards{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(190px,1fr);gap:8px;overflow-x:auto;scroll-snap-type:x mandatory;overscroll-behavior-x:contain;padding-bottom:4px}
.cards>.card{scroll-snap-align:start}
.cards>.empty{grid-column:1/-1}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:8px;display:grid;gap:4px;min-width:0;align-content:start}
.card h3{margin:0;font:500 .68rem "IBM Plex Mono",monospace;overflow-wrap:anywhere}
.card .meta{font-size:.66rem;color:var(--muted)}.card .meta .warn{color:var(--r-ink)}
.card .plot{border:0}
.plot.img{aspect-ratio:1;width:100%}.plot.sc{aspect-ratio:1;width:100%}
body .card table.mt{table-layout:auto;width:100%}
body .card table.mt th,body .card table.mt td{padding:2px 4px;font-size:.68rem;letter-spacing:0;text-align:right}
body .card table.mt th{font-size:.56rem;border-top:0}
.notes{display:grid;gap:8px;padding:0 12px 12px;font-size:.78rem;color:var(--muted)}.notes b{color:var(--ink);font-weight:600}.notes p{margin:0;max-width:95ch}
"""

SCRIPT = r"""
{
const D = JSON.parse(document.getElementById("payload").textContent);
const MAX_QUAL = 2, COMPACT = 1, KEYS = "abcdefghijklmnopqrstuvwxyz".split("");
const M = Object.fromEntries(D.metrics.map(m => [m.key, m]));
const REC = ["mpjpe", "pa_mpjpe", "pve", "abs_mpjpe", "transl_err_m"];
const TABS = {quant: "quantitative", qual: "qualitative"};
const state = {tab: "quant", metric: "mpjpe", sort: {}, openGroups: [], hideRetrain: false, hideStatic: false, wide: true, queueOpen: false,
  open: [], on: {}, terms: {}, cols: {}, x: "step", gt: true, lidar: true, cone: true, preset: null};
try { Object.assign(state, JSON.parse(localStorage.getItem("board") || "{}")); } catch (e) {}
const fromHash = () => { const h = location.hash.slice(1); const t = Object.keys(TABS).find(k => TABS[k] === h); if (t) state.tab = t; };
fromHash();
D.metrics.forEach(m => { if (typeof state.on[m.key] !== "boolean") state.on[m.key] = true; });
if (!Array.isArray(state.open)) state.open = [...new Set([...(state.openQ || []), ...(state.openL || [])])]; delete state.openQ; delete state.openL;
function save() { try { localStorage.setItem("board", JSON.stringify(state)); } catch (e) {} }

const esc = t => String(t).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const finite = v => v != null && Number.isFinite(v);
function isWide() { return state.wide !== false; }
function fmt(key, v) { if (!finite(v)) return "–"; if (key === "transl_err_m") return v.toFixed(3); if (key === "map") return v.toFixed(2); return v.toFixed(1); }
function unit(key) { return key === "transl_err_m" ? "metres, lower is better" : key === "map" ? "3D box mAP, higher is better" : "mm, lower is better"; }
function ranks(rows, k, hi) { const valid = rows.map((r, i) => [i, r.v[k]]).filter(([i, v]) => finite(v) && !rows[i].retrain); valid.sort((a, b) => hi ? b[1] - a[1] : a[1] - b[1]); const out = {}; valid.slice(0, 3).forEach(([i], p) => out[i] = p); return out; }
function beats(rows, k, hi) { const ref = rows.filter(r => r.kind === "static" && finite(r.v[k])).map(r => r.v[k]); if (!ref.length) return new Set(); const bar = hi ? Math.max(...ref) : Math.min(...ref); const s = new Set(); rows.forEach((r, i) => { if (r.kind === "ours" && finite(r.v[k]) && (hi ? r.v[k] > bar : r.v[k] < bar)) s.add(i); }); return s; }
function splitName(label) { label = label.replace(/^ours · /, ""); let head = label, rest = ""; const cut = Math.min(...[label.indexOf(" ("), label.indexOf(", ")].filter(i => i > 0)); if (Number.isFinite(cut)) { head = label.slice(0, cut); rest = label.slice(cut).replace(/^[ ,(]+/, "").replace(/\)$/, ""); } if (head.length > 28) { const j = head.lastIndexOf(" · "); if (j > 8) { rest = head.slice(j + 3) + (rest ? " · " + rest : ""); head = head.slice(0, j); } } return [head, rest]; }
function splitTitle(t) { const i = t.indexOf(":"); if (i > 0) return [t.slice(0, i), t.slice(i + 1).trim()]; const j = t.indexOf(" ("); if (j > 0) return [t.slice(0, j), t.slice(j + 2).replace(/\)$/, "")]; return [t, ""]; }
function tag(r) { if (r.kind !== "ours" || r.labels == null) return ""; return r.labels === "" ? '<span class="tag no">✗ kp</span>' : `<span class="tag yes">✓ ${esc(r.labels)}</span>`; }
const TREND = {u: ["↗", "improved at 4–5 of the last 5 evaluations"], s: ["→", "improved at 2–3 of the last 5 evaluations"], d: ["↘", "improved at 0–1 of the last 5 evaluations"]};
function trendMark(r, k) { const t = r.tr && TREND[r.tr[k]]; return t && finite(r.v[k]) ? `<span class="tr" title="${t[1]}">${t[0]}</span>` : ""; }
const SW = (v, t) => `<span><i class="sw" style="background:var(--${v}-bg)"></i>${t}</span>`;
function groupKey(rows) { return `<div class="legend gk">${SW("g", "best")}${SW("y", "second")}${SW("r", "third")}${rows.some(r => r.kind === "static") && rows.some(r => r.kind === "ours") ? SW("b", "beats every pipeline") : ""}</div>`; }
function shortName(r) { return r.short || splitName(r.label)[0]; }
function nameCell(r) { return `${tag(r)}${esc(shortName(r))}`; }

// one fetch per data file, shared by every row and both tabs
const EMBED = (() => { const el = document.getElementById("files"); try { return el ? JSON.parse(el.textContent) : null; } catch (e) { return null; } })();
// the page as served, before any rendering: the base of the downloadable copy
const PRISTINE = "<!DOCTYPE html>\n" + document.documentElement.outerHTML;
const files = new Map();
function load(name) {
  if (EMBED && name in EMBED) return EMBED[name] ? Promise.resolve(EMBED[name]) : Promise.reject(new Error("not packed: " + name));
  if (!files.has(name)) files.set(name, fetch("data/" + name).then(r => { if (!r.ok) throw new Error(r.status + " " + name); return r.json(); }));
  return files.get(name);
}

// ---------- shared plot helpers
const CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "select2d", "lasso2d"]};
const FLAT = {...CONFIG, displayModeBar: false};
function base(extra) { return Object.assign({paper_bgcolor: css("--panel"), plot_bgcolor: css("--panel"), showlegend: false, font: {family: "IBM Plex Mono, ui-monospace, monospace", size: 10, color: css("--muted")}}, extra); }
function ax(extra) { return Object.assign({gridcolor: css("--rule"), linecolor: css("--rule"), zeroline: false, tickfont: {size: 9}, nticks: 4}, extra); }
function empty(el, text) { Plotly.purge(el); el.innerHTML = `<div class="empty">${esc(text)}</div>`; }
function grid(R, C, gx, gy) { const w = (1 - gx * (C - 1)) / C, h = (1 - gy * (R - 1)) / R; return (ri, ci) => ({x0: ci * (w + gx), y1: 1 - ri * (h + gy), w, h}); }

// ---------- quantitative
function epochOf(ep) {
  if (!ep || ep.length < 2) return null;
  return s => { let i = 1; while (i < ep.length - 1 && ep[i][0] < s) i++; const [s0, e0] = ep[i - 1], [s1, e1] = ep[i]; return s1 > s0 ? e0 + (e1 - e0) * (s - s0) / (s1 - s0) : e1; };
}
// a series is one row on a figure: {name, color, r, c (its curves) or o (its record)}
function lossFig(el, ser) {
  const have = ser.filter(s => s.c), all = new Set(have.flatMap(s => Object.keys(s.c.loss)));
  const names = D.terms.filter(n => all.has(n) && state.terms[n] !== false);
  if (!names.length) return empty(el, all.size ? "no loss term checked" : "no train loss logged");
  const C = Math.min(3, names.length), R = Math.ceil(names.length / C), at = grid(R, C, 0.07, 0.42 / Math.max(R, 1) * 0.5);
  el.style.height = (R * 105 + 30) + "px";
  const layout = base({margin: {l: 34, r: 4, t: 14, b: 20}, annotations: []}), tr = [];
  names.forEach((n, i) => {
    const ri = Math.floor(i / C), ci = i % C, g = at(ri, ci), k = i ? i + 1 : "", xa = "x" + k, ya = "y" + k;
    const pos = have.every(s => !s.c.loss[n] || s.c.loss[n].every(p => p[1] > 0));
    layout["xaxis" + k] = ax({domain: [g.x0, g.x0 + g.w], anchor: ya, nticks: 3, showticklabels: ri === R - 1 || i + C >= names.length});
    layout["yaxis" + k] = ax({domain: [g.y1 - g.h, g.y1], anchor: xa, nticks: 3, type: pos ? "log" : "linear", exponentformat: "power"});
    layout.annotations.push({text: `<b>${esc(n)}</b>`, x: g.x0, y: g.y1, xref: "paper", yref: "paper", xanchor: "left", yanchor: "bottom", showarrow: false, font: {size: 9, color: css("--ink")}});
    have.forEach(s => { const pts = s.c.loss[n]; if (!pts) return; const toX = state.x === "epoch" ? epochOf(s.c.epoch) : null;
      tr.push({type: "scatter", mode: "lines", x: pts.map(p => toX ? toX(p[0]) : p[0]), y: pts.map(p => p[1]), xaxis: xa, yaxis: ya, line: {color: s.color, width: 1.4},
        hovertemplate: `${esc(s.name)}<br>${esc(n)} %{y:.4g}<br>${state.x} %{x:.${toX ? 2 : 0}f}<extra></extra>`}); });
  });
  Plotly.react(el, tr, layout, FLAT);
}
function evalFig(el, ser) {
  const ms = D.metrics.filter(m => state.on[m.key]);
  if (!ms.length) return empty(el, "no eval param checked");
  const have = ser.filter(s => s.c && Object.keys(s.c.eval).length);
  if (!have.length && !ser.some(s => s.r.kind === "static")) return empty(el, "no evaluation logged");
  let xmax = 0;
  have.forEach(s => { const toX = state.x === "epoch" ? epochOf(s.c.epoch) : null; Object.values(s.c.eval).forEach(p => p.forEach(q => xmax = Math.max(xmax, toX ? toX(q[0]) : q[0]))); });
  xmax = xmax || 1;
  const R = D.splits.length, C = ms.length, at = grid(R, C, C > 4 ? 0.035 : 0.05, 0.09), showRef = ser.every(s => s.r.kind !== "static");
  const layout = base({margin: {l: 40, r: 6, t: 18, b: 22}, hovermode: "closest", annotations: []}), tr = [];
  D.splits.forEach((sp, ri) => ms.forEach((m, ci) => {
    const n = ri * C + ci + 1, k = n === 1 ? "" : n, xa = "x" + k, ya = "y" + k, g = at(ri, ci);
    layout["xaxis" + k] = ax({domain: [g.x0, g.x0 + g.w], anchor: ya, matches: n === 1 ? undefined : "x", showticklabels: ri === R - 1, range: [0, xmax], nticks: 3});
    layout["yaxis" + k] = ax({domain: [g.y1 - g.h, g.y1], anchor: xa, nticks: 3, title: ci === 0 ? {text: sp.short, font: {size: 10, color: css("--ink")}} : undefined});
    if (ri === 0) layout.annotations.push({text: `<b>${esc(m.label)}</b>`, x: g.x0 + g.w / 2, y: 1, xref: "paper", yref: "paper", yanchor: "bottom", showarrow: false, font: {size: 10, color: css("--ink")}});
    const key = sp.tag + "_" + m.key, dec = m.key === "transl_err_m" ? 3 : m.key === "map" ? 2 : 1, ref = D.best_static[key];
    let any = false;
    ser.forEach(s => {
      const pts = s.c && s.c.eval[key];
      if (pts && pts.length) { any = true; const toX = state.x === "epoch" ? epochOf(s.c.epoch) : null;
        tr.push({type: "scatter", mode: pts.length > 1 ? "lines" : "markers", x: pts.map(p => toX ? toX(p[0]) : p[0]), y: pts.map(p => p[1]), xaxis: xa, yaxis: ya,
          line: {color: s.color, width: 1.5}, marker: {color: s.color, size: 5}, hovertemplate: `${esc(s.name)}<br>${esc(sp.short)} ${esc(m.label)} %{y:.${dec}f}<br>${state.x} %{x:.${toX ? 2 : 0}f}<extra></extra>`}); }
      else if (s.r.kind === "static" && finite(s.r.v[key])) { any = true;
        tr.push({type: "scatter", mode: "lines", x: [0, xmax], y: [s.r.v[key], s.r.v[key]], xaxis: xa, yaxis: ya, line: {color: s.color, width: 1.3, dash: "dash"},
          hovertemplate: `${esc(s.name)} (table value) ${fmt(m.key, s.r.v[key])}<extra></extra>`}); }
    });
    if (showRef && finite(ref)) tr.push({type: "scatter", mode: "lines", x: [0, xmax], y: [ref, ref], xaxis: xa, yaxis: ya, line: {color: css("--muted"), width: 1, dash: "dash"},
      hovertemplate: `best published pipeline ${fmt(m.key, ref)}<extra></extra>`});
    if (!any) layout.annotations.push({text: m.key === "pve" && sp.tag === "W" ? "no mesh label" : "not logged", x: g.x0 + g.w / 2, y: g.y1 - g.h / 2, xref: "paper", yref: "paper", showarrow: false, font: {size: 9, color: css("--muted")}});
  }));
  Plotly.react(el, tr, layout, FLAT);
}
function mini(r) {
  const cells = ["<span></span>", ...D.metrics.map(m => `<span class="h">${esc(m.label)}</span>`)];
  D.splits.forEach(s => { cells.push(`<span class="s">${esc(s.short)}</span>`); D.metrics.forEach(m => cells.push(`<span class="v">${fmt(m.key, r.v[s.tag + "_" + m.key])}</span>`)); });
  return `<div class="mini">${cells.join("")}</div>`;
}
// the long description and the citation live at the bottom of an open row
const QUOTE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 18h5l2-4V6H3v8h3zm10 0h5l2-4V6h-7v8h3z"/></svg>';
function foot(r) {
  const about = [], full = r.label.replace(/^ours · /, "");
  if (full !== shortName(r)) about.push(`<b>${esc(full)}</b>`);
  [r.note, r.footnote].filter(Boolean).forEach(t => about.push(esc(t)));
  if (r.run) about.push("run " + esc(r.run));
  if (r.retrain) about.push(`<span class="why">retrain: ${esc(r.retrain)}</span>`);
  const cite = r.bib ? `<button type="button" class="cite" aria-expanded="false" title="BibTeX from the paper's refs.bib">${QUOTE}cite</button>` : "";
  return about.length || cite ? `<div class="xfoot"><div class="about">${about.join(" · ")}</div>${cite}</div>` : "";
}
function bindFoot(box, r) {
  const b = box.querySelector(".cite"); if (!b) return;
  b.onclick = e => { e.stopPropagation(); let pre = box.querySelector("pre.bib");
    if (pre) { pre.remove(); b.setAttribute("aria-expanded", "false"); return; }
    pre = document.createElement("pre"); pre.className = "bib"; pre.textContent = r.bib; b.parentElement.appendChild(pre); b.setAttribute("aria-expanded", "true");
    if (navigator.clipboard) navigator.clipboard.writeText(r.bib).then(() => { b.lastChild.textContent = "cite · copied"; }).catch(() => {}); };
}
const curvesHtml = '<div class="xgrid"><div><div class="ph">train loss terms · rolling median</div><div class="plot lossf"><div class="empty">loading…</div></div></div>'
  + '<div><div class="ph">validation · rows: sets · columns: eval params · dashed: published pipeline at its table value</div><div class="plot evalf"><div class="empty">loading…</div></div></div></div>';
function drawCurves(host, ser) {
  const files = ser.map(s => s.r.kind === "ours" && s.r.file ? load(s.r.file).catch(() => null) : Promise.resolve(null));
  Promise.all(files).then(ds => {
    if (!host.isConnected) return;
    const full = ser.map((s, i) => Object.assign({}, s, {c: ds[i] && ds[i].curves}));
    const lf = host.querySelector(".lossf"), ef = host.querySelector(".evalf"); lf.innerHTML = ""; ef.innerHTML = "";
    lossFig(lf, full); evalFig(ef, full);
  });
}
function fillQuant(box, r) {
  const curves = r.kind === "ours" && r.file;
  box.innerHTML = (isWide() ? "" : mini(r)) + (curves ? curvesHtml
    : `<div class="fn">${r.kind === "static" ? "published pipeline: table values only, no training curves" : "reported numbers only"}</div>`) + foot(r); bindFoot(box, r);
  if (curves) drawCurves(box, [{r, name: shortName(r), color: css("--spark")}]);
}

// ---------- qualitative
const dec16 = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Int16Array(u.buffer); };
let FI = null, FJ, FK;
function faces(b64) { if (FI) return; const f = dec16(b64); FI = []; FJ = []; FK = []; for (let i = 0; i < f.length; i += 3) { FI.push(f[i]); FJ.push(f[i + 1]); FK.push(f[i + 2]); } }
const cache = new Map();
function xyz(b64, c) {
  if (!b64) return null; const key = b64.length + ":" + b64.slice(0, 48) + c.join();
  if (cache.has(key)) return cache.get(key);
  const q = dec16(b64), n = q.length / 3, x = new Array(n), y = new Array(n), z = new Array(n);
  for (let i = 0; i < n; i++) { x[i] = q[3 * i] / 1000 + c[0]; y[i] = q[3 * i + 1] / 1000 + c[1]; z[i] = q[3 * i + 2] / 1000 + c[2]; }
  const out = {x, y, z}; cache.set(key, out); return out;
}
function project(K, p, step) { const u = [], v = []; for (let i = 0; i < p.x.length; i += step) { const z = p.z[i]; if (z < 1e-3) continue; u.push(K[0][0] * p.x[i] / z + K[0][2]); v.push(K[1][1] * p.y[i] / z + K[1][2]); } return {u, v}; }
function imageFig(s, list) {
  const tr = list.filter(m => m.o).map(m => { const q = project(s.K, xyz(m.o.verts, s.centre), 6);
    return {type: "scatter", mode: "markers", x: q.u, y: q.v, marker: {size: 2.5, color: m.color, opacity: 0.55}, name: m.name, hoverinfo: "name"}; });
  if (state.gt && s.kp2d.length) tr.push({type: "scatter", mode: "markers", x: s.kp2d.map(p => p[0]), y: s.kp2d.map(p => p[1]), name: "ground truth 2D joints", marker: {size: 7, color: "rgba(255,255,255,0.92)", line: {color: "#111", width: 1.5}}, hoverinfo: "name"});
  return [tr, base({images: [{source: s.image, xref: "x", yref: "y", x: 0, y: 0, sizex: 256, sizey: 256, xanchor: "left", yanchor: "top", layer: "below", sizing: "stretch"}],
    xaxis: {range: [0, 256], visible: false, constrain: "domain"}, yaxis: {range: [256, 0], visible: false, scaleanchor: "x"}, margin: {l: 0, r: 0, t: 0, b: 0}})];
}
// the camera sits at the origin of this frame (x right, y down, z forward):
// the crop's viewing cone, a ray to the label's centre and one to each
// predicted mesh's centre; the angle between rays is the sideways error,
// the gap along them the depth error
function cone(s, list) {
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const pcs = list.filter(m => m.o).map(m => ({m, p: (p => [mean(p.x), mean(p.y), mean(p.z)])(xyz(m.o.verts, s.centre))}));
  const far = 1.15 * Math.max(s.centre[2], ...pcs.map(q => q.p[2]), 1), K = s.K;
  const ray = (u, v) => [(u - K[0][2]) / K[0][0] * far, (v - K[1][2]) / K[1][1] * far, far];
  const c = [ray(0, 0), ray(256, 0), ray(256, 256), ray(0, 256)], x = [], y = [], z = [];
  const seg = (p, q) => { x.push(p[0], q[0], null); y.push(p[1], q[1], null); z.push(p[2], q[2], null); };
  c.forEach((p, i) => { seg([0, 0, 0], p); seg(p, c[(i + 1) % 4]); });
  const out = [{type: "scatter3d", mode: "lines", x, y, z, name: "camera cone (crop)", line: {color: css("--muted"), width: 2}, hoverinfo: "name"},
    {type: "scatter3d", mode: "markers", x: [0], y: [0], z: [0], name: "camera", marker: {size: 5, color: css("--ink"), symbol: "square"}, hoverinfo: "name"}];
  const toward = (p, name, color, dash) => { const k = far / p[2]; out.push({type: "scatter3d", mode: "lines", x: [0, p[0] * k], y: [0, p[1] * k], z: [0, far], name, line: {color, width: 3, dash}, hoverinfo: "name"}); };
  toward(s.centre, `ray to the label centre (${s.centre[2].toFixed(1)} m)`, css("--gtc"), "dash");
  pcs.forEach(({m, p}) => toward(p, `ray to ${m.name}'s mesh centre (${p[2].toFixed(1)} m)`, m.color, "solid"));
  return out;
}
function sceneFig(s, list) {
  const tr = list.filter(m => m.o).map(m => { const p = xyz(m.o.verts, s.centre);
    return {type: "mesh3d", x: p.x, y: p.y, z: p.z, i: FI, j: FJ, k: FK, name: m.name, color: m.color, opacity: 0.5, hoverinfo: "name", lighting: {ambient: 0.55, diffuse: 0.7, specular: 0.05, roughness: 0.9}}; });
  if (state.gt) {
    if (s.gt_mesh) { const g = xyz(s.gt_mesh, s.centre); tr.push({type: "mesh3d", x: g.x, y: g.y, z: g.z, i: FI, j: FJ, k: FK, name: "ground truth mesh", color: css("--gtc"), opacity: 0.18, hoverinfo: "name"}); }
    const j = xyz(s.gt_joints, s.centre); tr.push({type: "scatter3d", mode: "markers", x: j.x, y: j.y, z: j.z, name: "ground truth joints", marker: {size: 3.5, color: css("--gtc"), symbol: "diamond"}, hoverinfo: "name"});
  }
  if (state.lidar && s.points) { const p = xyz(s.points, s.centre); tr.push({type: "scatter3d", mode: "markers", x: p.x, y: p.y, z: p.z, name: `LiDAR returns fed to the model (${s.n_points})`, marker: {size: 1.8, color: css("--lidar"), opacity: 0.9}, hoverinfo: "name"}); }
  if (state.cone) tr.push(...cone(s, list));
  const a = t => ({title: {text: t, font: {size: 9}}, color: css("--muted"), gridcolor: css("--rule"), zerolinecolor: css("--rule"), backgroundcolor: css("--panel"), showbackground: true, tickfont: {size: 8}, nticks: 4});
  return [tr, base({scene: {aspectmode: "data", xaxis: a("x right"), yaxis: a("y down"), zaxis: a("z forward"), camera: {up: {x: 0, y: -1, z: 0}, eye: {x: 0.6, y: -0.85, z: -2.9}}}, margin: {l: 0, r: 0, t: 0, b: 0}})];
}
function recTable(list) {
  const ks = REC.filter(k => state.on[k] !== false), named = list.length > 1;
  const best = Object.fromEntries(ks.map(k => { const v = list.map(m => m.o && m.o.m[k]).filter(finite); return [k, v.length > 1 ? Math.min(...v) : null]; }));
  return `<table class="mt"><thead><tr>${named ? "<th></th>" : ""}${ks.map(k => `<th>${esc(M[k].label)}</th>`).join("")}</tr></thead><tbody>`
    + list.map(m => `<tr class="${m.cls || ""}">${named ? `<td><i class="dot"></i></td>` : ""}${ks.map(k => { const v = m.o && m.o.m[k]; return `<td class="${finite(v) && v === best[k] ? "best" : ""}">${fmt(k, v)}</td>`; }).join("")}</tr>`).join("")
    + "</tbody></table>";
}
// five records with every given row's mesh; each row = {r, name, color, cls}
function drawSamples(host, ser) {
  Promise.all([load("shared.json"), ...ser.map(s => s.r.file ? load(s.r.file).catch(() => null) : Promise.resolve(null))]).then(([sh, ...ds]) => {
    if (!host.isConnected) return;
    const live = ser.map((s, i) => Object.assign({}, s, {q: ds[i] && ds[i].q, note: ds[i] && ds[i].note})).filter(s => s.q);
    if (!live.length) { host.innerHTML = `<div class="empty">${esc((ds.find(d => d && d.note) || {}).note || "no meshes for this row yet")}</div>`; return; }
    faces(sh.faces);
    const all = sh.sources.flatMap(src => src.samples.map((s, i) => ({s, set: src.name, list: live.map(m => ({name: m.name, color: m.color, cls: m.cls, o: (m.q[src.id] || [])[i]}))})));
    host.innerHTML = all.map(({s, set, list}) => {
      const gt = s.gt_mesh ? "SMPL label mesh" : "3D keypoints only, no mesh label", o = list[0].o;
      const miss = list.filter(m => !m.o).map(m => m.name), clip = list.filter(m => m.o && m.o.clipped).map(m => m.name);
      return `<article class="card"><h3><b>${esc(set)}</b> ${esc(s.key)}</h3><div class="meta">${o && o.depth_m != null ? o.depth_m + " m away · " : ""}${s.n_points} returns · label: ${gt}`
        + `${miss.length ? ` · <span class="warn">no prediction: ${esc(miss.join(", "))}</span>` : ""}${clip.length ? ` · <span class="warn">clipped: ${esc(clip.join(", "))}</span>` : ""}</div>`
        + `<div class="plot img"></div><div class="plot sc"></div>${recTable(list)}</article>`;
    }).join("");
    const cards = host.querySelectorAll(".card");
    all.forEach(({s, list}, i) => {
      const [ti, li] = imageFig(s, list), [ts, ls] = sceneFig(s, list);
      Plotly.react(cards[i].querySelector(".img"), ti, li, FLAT); Plotly.react(cards[i].querySelector(".sc"), ts, ls, CONFIG);
    });
  }).catch(e => { if (host.isConnected) host.innerHTML = `<div class="empty">could not load: ${esc(e.message)}</div>`; });
}
function fillQual(box, r) {
  box.innerHTML = (isWide() ? "" : mini(r)) + (r.file ? `<div class="cards"><div class="empty">loading…</div></div>` : `<div class="fn">reported numbers only: nothing to draw</div>`) + foot(r); bindFoot(box, r);
  if (r.file) drawSamples(box.querySelector(".cards"), [{r, name: shortName(r), color: css("--s1")}]);
}

// ---------- compare: up to three rows switched on, each in its own colour
const SL = ["s1", "s2", "s3"], ROWS = new Map();
D.groups.forEach(g => g.rows.forEach(r => { const k = r.mid || r.label; if (!ROWS.has(k)) ROWS.set(k, r); }));
const rowKey = r => r.mid || r.label;
if (!Array.isArray(state.cmp) || state.cmp.length !== 3) state.cmp = [null, null, null];
state.cmp = state.cmp.map(k => k && ROWS.has(k) ? k : null);
if (!Array.isArray(state.cmpOrder)) state.cmpOrder = [];
state.cmpOrder = state.cmpOrder.filter(k => state.cmp.includes(k)); state.cmp.forEach(k => { if (k && !state.cmpOrder.includes(k)) state.cmpOrder.push(k); });
const cmpSlot = key => state.cmp.indexOf(key);
function toggleCmp(key) {
  const k = cmpSlot(key);
  if (k >= 0) { state.cmp[k] = null; state.cmpOrder = state.cmpOrder.filter(x => x !== key); }
  else { let free = state.cmp.indexOf(null); if (free < 0) { free = cmpSlot(state.cmpOrder.shift()); } state.cmp[free] = key; state.cmpOrder.push(key); }
  save(); render();
}
function renderCompare() {
  const host = document.getElementById("cmp");
  host.querySelectorAll(".js-plotly-plot").forEach(p => Plotly.purge(p));
  const ser = state.cmp.map((key, k) => key ? {key, r: ROWS.get(key), name: shortName(ROWS.get(key)), color: css("--" + SL[k]), cls: SL[k]} : null).filter(Boolean);
  let h = `<div class="chead"><h2>Compare</h2>`;
  if (!ser.length) { host.innerHTML = h + '<span class="hint">switch on up to three rows with the switch at the right end of each row; a fourth replaces the oldest</span></div>'; return; }
  h += ser.map(s => `<button type="button" class="cchip ${s.cls}" data-key="${esc(s.key)}" title="remove from the comparison"><i class="dot"></i>${esc(s.name)} ×</button>`).join("") + "</div>";
  const wide = isWide(), shown = D.metrics.filter(m => state.cols[m.key]), use = wide && shown.length ? shown : D.metrics;
  h += `<div class="wrap"><table class="cv"><thead><tr><th></th>${D.splits.map(sp => `<th class="split" colspan="${use.length}">${esc(sp.short)}</th>`).join("")}</tr>`
    + `<tr><th>method</th>${D.splits.map(() => use.map(m => `<th>${esc(m.label)}</th>`).join("")).join("")}</tr></thead><tbody>`;
  const cols = D.splits.flatMap(sp => use.map(m => ({k: sp.tag + "_" + m.key, hi: m.higher, m: m.key})));
  const best = Object.fromEntries(cols.map(c => { const v = ser.map(s => s.r.v[c.k]).filter(finite); return [c.k, v.length > 1 ? (c.hi ? Math.max(...v) : Math.min(...v)) : null]; }));
  ser.forEach(s => { h += `<tr class="${s.cls}"><td class="name"><i class="dot"></i>${tag(s.r)}${esc(s.name)}</td>` + cols.map(c => { const v = s.r.v[c.k]; return `<td class="${finite(v) && v === best[c.k] ? "best" : ""}">${fmt(c.m, v)}</td>`; }).join("") + "</tr>"; });
  h += "</tbody></table></div>";
  h += state.tab === "quant" ? curvesHtml : '<div class="cards"><div class="empty">loading…</div></div>';
  host.innerHTML = h;
  host.querySelectorAll(".cchip").forEach(b => b.onclick = () => toggleCmp(b.dataset.key));
  if (state.tab === "quant") drawCurves(host, ser); else drawSamples(host.querySelector(".cards"), ser);
}

// ---------- table
// one list of open rows for both tabs; each open row keeps a pane per tab, drawn once and then only shown or hidden
function openList() { return state.open; }
function toggle(id) {
  const L = state.open, i = L.indexOf(id);
  if (i >= 0) L.splice(i, 1); else L.push(id);
  save(); render();
}
const rowOf = id => { const [gi, ri] = id.split(":").map(Number); return D.groups[gi].rows[ri]; };
// what a drawn pane depends on: when this changes the panes are drawn again
function paneSig() { return JSON.stringify([isWide(), state.x, state.on, state.terms, state.gt, state.lidar, state.cone, effectiveDark()]); }
const purge = el => el.querySelectorAll(".js-plotly-plot").forEach(p => Plotly.purge(p));
// WebGL allows only so many 3D views: the qualitative pane is drawn for the most recently opened rows only
function trimQual() {
  const recent = state.open.slice(-MAX_QUAL);
  document.querySelectorAll('#groups .xbox > .pane[data-t="qual"]').forEach(p => { if (!p.dataset.stub && !recent.includes(p.parentElement.dataset.x)) { purge(p); p.remove(); } });
}
function showPane(box) {
  const t = state.tab, id = box.dataset.x, r = rowOf(id);
  let p = box.querySelector(`:scope > .pane[data-t="${t}"]`);
  const allowed = t === "quant" || state.open.slice(-MAX_QUAL).includes(id);
  if (p && (p.dataset.stub ? allowed : !allowed)) { purge(p); p.remove(); p = null; }
  box.querySelectorAll(":scope > .pane").forEach(x => { x.hidden = x.dataset.t !== t; });
  if (p) { p.querySelectorAll(".js-plotly-plot").forEach(x => Plotly.Plots.resize(x)); return; }
  p = document.createElement("div"); p.className = "pane"; p.dataset.t = t; box.appendChild(p);
  if (!allowed) {
    p.dataset.stub = "1";
    p.innerHTML = `<div class="fn">3D views are drawn for the ${MAX_QUAL} most recently opened rows only. <button type="button" class="drawhere">draw this row</button></div>`;
    p.querySelector(".drawhere").onclick = e => { e.stopPropagation(); state.open = [...state.open.filter(x => x !== id), id]; save(); trimQual(); document.querySelectorAll("#groups .xbox").forEach(showPane); };
    return;
  }
  if (t === "qual") trimQual();
  (t === "quant" ? fillQuant : fillQual)(p, r);
}
function setTab(t) {
  if (!TABS[t]) return;
  state.tab = t; save(); history.replaceState(null, "", "#" + TABS[t]);
  document.body.classList.toggle("t-quant", t === "quant"); document.body.classList.toggle("t-qual", t === "qual");
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === t));
  document.querySelectorAll("#groups .xbox").forEach(showPane);
  renderCompare();
}
function queueHtml() {
  if (!D.queue_known) return "";
  if (!D.live.length) return '<span class="chip">queue empty</span>';
  const nr = D.live.filter(j => !j.queued).length, np = D.live.length - nr;
  let h = `<button class="chip sum" id="qtog">${nr} running · ${np} pending ${state.queueOpen ? "▾" : "▸"}</button>`;
  if (state.queueOpen) { h += '<div class="live">'; D.live.filter(j => !j.queued).forEach(j => { const pct = j.target ? Math.min(100, 100 * j.step / j.target) : 0;
    h += `<div><b>${esc(j.name)}</b><span>${j.step.toLocaleString()} / ${j.target.toLocaleString()} ${esc(j.kind)}</span><span class="bar"><i style="width:${pct.toFixed(0)}%"></i></span><span>${esc(j.eta)}</span></div>`; });
    if (np) h += `<div><span>${np} queued, waiting for nodes</span></div>`; h += "</div>"; }
  return h;
}
// ---------- settings: five presets, every control applies live; copy only hands a new preset to the agent
// 1 All and 2 Compact are fixed; Compact takes over by itself when the table no longer fits the window
const ALLM = D.metrics.map(m => m.key);
const PRESETS = [
  {name: "All", metric: "mpjpe", layout: "full", cols: ALLM, rows: {hideStatic: false, hideRetrain: false}, x: "step", eval: ALLM, terms: D.terms, samples: {gt: true, lidar: true, cone: true}},
  {name: "Compact", metric: "mpjpe", layout: "narrow", cols: ALLM, rows: {hideStatic: false, hideRetrain: false}, x: "step", eval: ["mpjpe", "transl_err_m", "map"], terms: ["loss"], samples: {gt: true, lidar: true, cone: true}},
  {name: "Pose", metric: "mpjpe", layout: "full", cols: ["mpjpe", "pa_mpjpe", "pve"], rows: {hideStatic: false, hideRetrain: false}, x: "step", eval: ["mpjpe", "pa_mpjpe", "pve"], terms: ["loss", "joints3d", "body_pose", "global_orient", "betas", "kp2d"], samples: {gt: true, lidar: false, cone: false}},
  {name: "Placement", metric: "transl_err_m", layout: "full", cols: ["abs_mpjpe", "transl_err_m"], rows: {hideStatic: false, hideRetrain: false}, x: "step", eval: ["abs_mpjpe", "transl_err_m"], terms: ["loss", "transl", "box3d"], samples: {gt: true, lidar: true, cone: true}},
  {name: "Detection", metric: "map", layout: "full", cols: ["map", "transl_err_m"], rows: {hideStatic: false, hideRetrain: false}, x: "step", eval: ["map"], terms: ["loss", "box3d", "box_conf"], samples: {gt: true, lidar: true, cone: true}},
];
const LAYOUT = {narrow: false, full: true};
function snap(P) {
  return {metric: P.metric, layout: P.layout, cols: ALLM.filter(k => P.cols.includes(k)), rows: {hideStatic: !!P.rows.hideStatic, hideRetrain: !!P.rows.hideRetrain},
    x: P.x, eval: ALLM.filter(k => P.eval.includes(k)), terms: D.terms.filter(n => P.terms.includes(n)), samples: {gt: !!P.samples.gt, lidar: !!P.samples.lidar, cone: !!P.samples.cone}};
}
function current() {
  return snap({metric: state.metric, layout: state.wide === false ? "narrow" : "full", cols: ALLM.filter(k => state.cols[k]),
    rows: {hideStatic: state.hideStatic, hideRetrain: state.hideRetrain}, x: state.x, eval: ALLM.filter(k => state.on[k]),
    terms: D.terms.filter(n => state.terms[n] !== false), samples: {gt: state.gt, lidar: state.lidar, cone: state.cone}});
}
function apply(P) {
  state.metric = P.metric; state.wide = LAYOUT[P.layout]; state.x = P.x;
  ALLM.forEach(k => { state.cols[k] = P.cols.includes(k); state.on[k] = P.eval.includes(k); });
  D.terms.forEach(n => { state.terms[n] = P.terms.includes(n); });
  Object.assign(state, P.rows, P.samples);
}
if (state.v !== 2 || !PRESETS[state.preset]) { state.v = 2; state.preset = 0; state.back = null; apply(PRESETS[0]); }
ALLM.forEach(k => { if (typeof state.cols[k] !== "boolean") state.cols[k] = true; });
const radios = (id, opts, val, set) => { const el = document.getElementById(id);
  el.innerHTML = opts.map(([v, l]) => `<button type="button" data-v="${esc(v)}" aria-pressed="${v === val}">${esc(l)}</button>`).join("");
  el.querySelectorAll("button").forEach(b => b.onclick = () => { set(b.dataset.v); save(); render(); }); };
const boxes = (id, opts, get, set) => { const el = document.getElementById(id);
  el.innerHTML = opts.map(([v, l]) => `<label><input type="checkbox" data-v="${esc(v)}"${get(v) ? " checked" : ""}>${esc(l)}</label>`).join("");
  el.querySelectorAll("input").forEach(i => i.onchange = () => { set(i.dataset.v, i.checked); save(); render(); }); };
function renderControls() {
  document.body.classList.toggle("t-quant", state.tab === "quant"); document.body.classList.toggle("t-qual", state.tab === "qual");
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === state.tab));
  const pr = document.getElementById("presets");
  pr.innerHTML = PRESETS.map((P, i) => `<button type="button" data-i="${i}" aria-pressed="${i === state.preset}">${i + 1} ${esc(P.name)}</button>`).join("");
  pr.querySelectorAll("button").forEach(b => b.onclick = () => { state.preset = +b.dataset.i; state.back = null; apply(PRESETS[state.preset]); save(); render(); });
  const modified = JSON.stringify(current()) !== JSON.stringify(snap(PRESETS[state.preset]));
  document.getElementById("mod").textContent = state.back ? "· compact: window too narrow" : modified ? "· changed" : "";
  radios("metric", D.metrics.map(m => [m.key, m.label]), state.metric, v => { state.metric = v; });
  boxes("cols", D.metrics.map(m => [m.key, m.label]), k => state.cols[k], (k, on) => { state.cols[k] = on; });
  radios("xaxis", [["step", "steps"], ["epoch", "epochs"]], state.x, v => { state.x = v; });
  boxes("params", D.metrics.map(m => [m.key, m.label]), k => state.on[k], (k, on) => { state.on[k] = on; });
  boxes("terms", D.terms.map(n => [n, n]), n => state.terms[n] !== false, (n, on) => { state.terms[n] = on; });
  for (const id of ["hideRetrain", "hideStatic", "gt", "lidar", "cone"]) { const el = document.getElementById(id); el.checked = state[id]; el.onchange = () => { state[id] = el.checked; save(); render(); }; }
}
function render() {
  const wide = isWide(); document.body.classList.toggle("wide", wide);
  document.getElementById("stamp").textContent = D.stamp;
  document.getElementById("unit").innerHTML = '<span class="lk">↑ higher is better · ↓ lower is better</span><span class="ml">' + D.metrics.map(m => `${esc(m.label)} ${m.higher ? "↑" : "↓"}`).join(" | ") + '</span><span class="lk">mm, transl in m</span>';
  document.getElementById("trendKey").innerHTML = '<span class="lk">Trend over the last 5 evaluations</span><span class="ml">↗ improving | → flat | ↘ getting worse</span>';
  renderControls();
  const q = document.getElementById("queue"); q.innerHTML = queueHtml(); const qt = document.getElementById("qtog"); if (qt) qt.onclick = () => { state.queueOpen = !state.queueOpen; save(); render(); };
  const host = document.getElementById("groups");
  const sig = paneSig(), keep = new Map();
  host.querySelectorAll(".xbox").forEach(b => { if (state.open.includes(b.dataset.x) && b.dataset.sig === sig) { keep.set(b.dataset.x, b); b.remove(); } });
  purge(host); host.innerHTML = "";
  const shown = D.metrics.filter(m => state.cols[m.key]), use = wide && shown.length ? shown : [M[state.metric]];
  const cols = D.splits.flatMap(s => use.map(m => ({k: s.tag + "_" + m.key, hi: m.higher, label: m.label})));
  const open = openList(), fills = [];
  D.groups.forEach((g, gi) => {
    let rows = g.rows.map((r, i) => ({...r, i}));
    if (state.hideRetrain) rows = rows.filter(r => !r.retrain);
    if (state.hideStatic) rows = rows.filter(r => r.kind !== "static");
    if (!rows.length) return;
    const sortKey = state.sort[gi], sc = cols.find(c => c.k === sortKey);
    if (sc) rows.sort((a, b) => { const x = a.v[sc.k], y = b.v[sc.k]; if (!finite(x)) return 1; if (!finite(y)) return -1; return sc.hi ? y - x : x - y; });
    const rk = Object.fromEntries(cols.map(c => [c.k, ranks(rows, c.k, c.hi)])), bl = Object.fromEntries(cols.map(c => [c.k, beats(rows, c.k, c.hi)]));
    const det = document.createElement("details"); det.className = "grp"; det.dataset.gi = gi;
    const anyOpen = rows.some(r => open.includes(gi + ":" + r.i));
    det.open = gi === 0 || state.openGroups.includes(gi) || anyOpen;
    const [th, tsub] = splitTitle(g.title);
    let h = `<summary title="press ${KEYS[gi] || ""} to open or close"><kbd class="gkey">${KEYS[gi] || ""}</kbd><span class="t">${esc(th)}${tsub ? `<small>${esc(tsub)}</small>` : ""}</span><span class="n">${rows.length} rows</span></summary><p class="desc">${esc(g.desc)}</p>${groupKey(rows)}<div class="wrap"><table><thead>`;
    h += "<tr><th></th>" + D.splits.map(s => `<th class="split" colspan="${use.length}">${esc(s.short)}</th>`).join("") + '<th class="swh"></th></tr>';
    h += "<tr><th>method</th>" + cols.map(c => `<th><button data-k="${c.k}">${esc(c.label)}${sortKey === c.k ? ' <span class="dir">▾</span>' : ""}</button></th>`).join("") + '<th class="swh" title="compare up to three rows at the bottom">compare</th></tr></thead><tbody>';
    let prev = null;
    rows.forEach((r, i) => {
      const div = prev === "static" && r.kind === "ours" ? " divider" : ""; prev = r.kind;
      const id = gi + ":" + r.i, isOpen = open.includes(id);
      h += `<tr class="row ${r.kind}${div}${r.retrain ? " retrain" : ""}${isOpen ? " open" : ""}" data-id="${id}" tabindex="0" role="button" aria-expanded="${isOpen}"><td class="name">${nameCell(r)}</td>`;
      cols.forEach(c => { const p = rk[c.k][i]; const cls = p != null ? ["g", "y", "r"][p] : (bl[c.k].has(i) ? "b" : ""); h += `<td class="${cls}">${trendMark(r, c.k)}${fmt(c.k.slice(2), r.v[c.k])}</td>`; });
      const ck = rowKey(r), cs = cmpSlot(ck);
      h += `<td class="swc"><input type="checkbox" role="switch" class="tog${cs >= 0 ? " " + SL[cs] : ""}" data-key="${esc(ck)}"${cs >= 0 ? " checked" : ""} aria-label="compare ${esc(shortName(r))}"></td></tr>`;
      if (isOpen) { h += `<tr class="xp"><td colspan="${cols.length + 2}"><div class="xbox" data-x="${id}"></div></td></tr>`; fills.push([id, r]); }
    });
    det.innerHTML = h + "</tbody></table></div>"; host.appendChild(det);
    det.addEventListener("toggle", () => { const og = new Set(state.openGroups); det.open ? og.add(gi) : og.delete(gi); state.openGroups = [...og]; save(); });
    det.querySelectorAll("tr.row").forEach(tr => { tr.onclick = () => toggle(tr.dataset.id); tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(tr.dataset.id); } }; });
    det.querySelectorAll("th button").forEach(b => b.onclick = e => { e.stopPropagation(); state.sort[gi] = state.sort[gi] === b.dataset.k ? null : b.dataset.k; save(); render(); });
  });
  host.querySelectorAll("input.tog").forEach(t => { t.onclick = e => e.stopPropagation(); t.onkeydown = e => e.stopPropagation(); t.onchange = () => toggleCmp(t.dataset.key); });
  renderCompare();
  fills.forEach(([id]) => { const box = host.querySelector(`.xbox[data-x="${id}"]`); if (!box) return;
    const old = keep.get(id); if (old) { box.replaceWith(old); showPane(old); } else { box.dataset.sig = sig; showPane(box); } });
  document.getElementById("schedBody").innerHTML = D.schedule.map(s => `<tr><td class="b">${esc(s.block)}</td><td>${esc(s.runs)}<br><small style="color:var(--muted)">${esc(s.sched)} · ${esc(s.why)}</small></td></tr>`).join("");
  document.getElementById("schedN").textContent = D.schedule.length + " blocks";
  stick();
}

document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => setTab(b.dataset.tab));
window.addEventListener("hashchange", () => { const h = location.hash.slice(1), t = Object.keys(TABS).find(k => TABS[k] === h); if (t && t !== state.tab) setTab(t); });
// hotkeys: 1 and 2 the tabs, a, b, c ... open or close a table and jump to it, 8 settings, 9 light or dark, 0 download
document.addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const tg = e.target; if (tg && (tg.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(tg.tagName))) return;
  const k = e.key.toLowerCase(), btn = {"8": "gear", "9": "theme", "0": "dl"}[k];
  if (k === "1" || k === "2") { e.preventDefault(); setTab(k === "1" ? "quant" : "qual"); return; }
  if (btn) { e.preventDefault(); e.stopPropagation(); document.getElementById(btn).click(); return; }
  const gi = KEYS.indexOf(k); if (gi < 0) return;
  const det = document.querySelector(`#groups details.grp[data-gi="${gi}"]`); if (!det) return;
  e.preventDefault(); det.open = !det.open; det.scrollIntoView({block: "start"});
});
// settings panel: the gear opens it, a click outside or Escape closes it
const gear = document.getElementById("gear"), panel = document.getElementById("settings");
const showPanel = on => { panel.hidden = !on; gear.setAttribute("aria-expanded", on); };
gear.onclick = e => { e.stopPropagation(); showPanel(panel.hidden); };
panel.addEventListener("click", e => e.stopPropagation());
document.addEventListener("click", () => showPanel(false));
document.addEventListener("keydown", e => { if (e.key === "Escape" && !panel.hidden) { showPanel(false); gear.focus(); } });
document.getElementById("copy").onclick = () => {
  const text = "LiDAR-BEDLAM scoreboard: turn these settings into a preset (presets 1 All and 2 Compact stay; say which of 3 to 5 it replaces and its name)\n"
    + JSON.stringify({base: PRESETS[state.preset].name, ...current()}, null, 1);
  const msg = document.getElementById("copied"), ta = document.getElementById("copyText");
  const fallback = () => { ta.value = text; ta.hidden = false; ta.focus(); ta.select(); msg.textContent = "copy from the box below"; };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(() => { ta.hidden = true; msg.textContent = "copied: paste it to your agent"; }, fallback); else fallback();
};
// Compact steps in when a full-width table overflows, and the previous settings return once the window is wide enough again
// how many pixels the widest table lacks: the table itself, or (fixed layout) text spilling out of its cells
function overflow() {
  let need = 0;
  document.querySelectorAll("#groups .wrap").forEach(w => {
    need = Math.max(need, w.scrollWidth - w.clientWidth);
    const t = w.querySelector("table"); if (!t) return;
    for (const tr of [t.tHead && t.tHead.rows[1], t.tBodies[0] && t.tBodies[0].rows[0]]) {
      if (!tr) continue; let spill = 0; for (const c of tr.cells) spill += Math.max(0, c.scrollWidth - c.clientWidth); need = Math.max(need, spill);
    }
  });
  return need;
}
function stick() {
  const root = document.documentElement.style, bar = document.querySelector("header.bar"), sm = document.querySelector("details.grp>summary");
  root.setProperty("--hdr", (bar ? bar.offsetHeight : 0) + "px"); root.setProperty("--sum", (sm ? sm.offsetHeight : 0) + "px");
  document.body.classList.toggle("scroll", !isWide() && overflow() > 1);
}
function fit() {
  if (!state.back && isWide()) { const need = overflow(); if (need > 1) { state.back = {preset: state.preset, set: current(), w: window.innerWidth + need}; state.preset = COMPACT; apply(PRESETS[COMPACT]); save(); render(); } }
  else if (state.back && window.innerWidth >= state.back.w) { const b = state.back; state.back = null; state.preset = b.preset; apply(b.set); save(); render(); }
}
let fitTimer = 0;
window.addEventListener("resize", () => { clearTimeout(fitTimer); fitTimer = setTimeout(() => { fit(); stick(); }, 120); });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
const themeWatch = new MutationObserver(render);
themeWatch.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
// light / dark: follows the viewer until switched, then remembered
const themeBtn = document.getElementById("theme");
function effectiveDark() { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; }
function labelTheme() { const dark = effectiveDark(); themeBtn.textContent = dark ? "☀" : "☾"; themeBtn.title = (dark ? "light mode" : "dark mode") + " [9]"; themeBtn.setAttribute("aria-pressed", dark); }
try { const t = localStorage.getItem("board-theme"); if (t === "dark" || t === "light") document.documentElement.dataset.theme = t; } catch (e) {}
themeBtn.onclick = () => { const t = effectiveDark() ? "light" : "dark"; document.documentElement.dataset.theme = t; try { localStorage.setItem("board-theme", t); } catch (e) {} labelTheme(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", labelTheme);
new MutationObserver(labelTheme).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
labelTheme();

// download: one self-contained HTML with every data file inlined
const dlBtn = document.getElementById("dl");
const DL = window.claude && typeof window.claude.use === "function" ? window.claude.use("downloads").catch(() => null) : Promise.resolve(null);
const within = (p, ms) => Promise.race([p, new Promise(r => setTimeout(() => r(null), ms))]);
async function download() {
  dlBtn.disabled = true;
  try {
    const names = ["shared.json", ...new Set(D.groups.flatMap(g => g.rows.map(r => r.file)).filter(Boolean))], packed = {};
    let n = 0;
    for (const name of names) { packed[name] = await load(name).catch(() => null); dlBtn.textContent = Math.round(100 * ++n / names.length) + "%"; }
    const tag = '<script type="application/json" id="files">' + JSON.stringify(packed).replace(/</g, "\\u003c") + "<" + "/script>";
    const open = '<script type="application/json" id="payload">';
    const html = EMBED ? PRISTINE.replace(/<script type="application\/json" id="files">[\s\S]*?<\/script>/, () => tag) : PRISTINE.replace(open, () => tag + "\n" + open);
    const stamp = String(D.stamp).replace(/[^0-9]+/g, "-").replace(/^-|-$/g, "");
    const filename = `lidar-bedlam-scoreboard-${stamp}.html`, blob = new Blob([html], {type: "text/html"});
    const dl = await within(DL, 3000);
    if (dl) {
      try { await dl.save({filename, data: blob}); dlBtn.textContent = "✓"; }
      catch (e) { dlBtn.textContent = e && e.code === "declined" ? "⤓" : "✕"; dlBtn.title = e && e.code !== "declined" ? "download unavailable in this view" : dlBtn.title; }
    } else {
      const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = filename; document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000); dlBtn.textContent = "⤓";
    }
  } catch (e) { dlBtn.textContent = "✕"; dlBtn.title = "download failed"; }
  finally { dlBtn.disabled = false; setTimeout(() => { if (!dlBtn.disabled) dlBtn.textContent = "⤓"; }, 4000); }
}
dlBtn.onclick = download;
render(); fit(); stick();
}
"""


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
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--no-meshes",
        action="store_true",
        help="use cached meshes only, never run a model",
    )
    ap.add_argument(
        "--stamp", default=datetime.now().strftime("%Y-%m-%d %H:%M")
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/board/site"))
    args = ap.parse_args(argv)

    data = board_data(
        args.root, args.baselines, args.configs, args.stamp, args.squeue_file
    )
    smpl = SmplModel(
        Path(load_config(config_of(sb.MAIN_RUN[0], args.configs)).body_models)
    )
    batches, sources = shared_samples(args.configs, smpl)
    fp = _fingerprint(sources)
    dev = torch.device(args.device)
    static = {label: folder for folder, label, _ in sb.STATIC_ROWS}

    out_data = args.out / "data"
    out_data.mkdir(parents=True, exist_ok=True)
    terms: set[str] = set()
    done: set[str] = set()
    for g in data["groups"]:
        for r in g["rows"]:
            mid, name = r["mid"], r["file"]
            if not mid or name in done:
                continue
            done.add(name)
            row: dict[str, Any]
            if r["kind"] == "ours":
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
            (out_data / name).write_text(
                json.dumps(row, separators=(",", ":"))
            )
    faces = base64.b64encode(np.asarray(smpl.faces, dtype="<i2").tobytes())
    (out_data / "shared.json").write_text(
        json.dumps(
            {"sources": sources, "faces": faces.decode()},
            separators=(",", ":"),
        )
    )
    data["terms"] = sorted(terms, key=lambda n: (n != "loss", n))
    data["sources"] = [{"id": s["id"], "name": s["name"]} for s in sources]
    (args.out / "index.html").write_text(page(data))
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    sys.stdout.write(
        f"wrote {args.out} ({len(done) + 2} files, {size / 1e6:.1f} MB)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
