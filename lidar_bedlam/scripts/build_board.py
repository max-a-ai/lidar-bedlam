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


def model_config(run: str, root: Path, configs: Path) -> TrainConfig:
    """The run's own ``config.json`` (with every override it was trained
    with), or the repo config ``eval_runs.sbatch`` would use."""
    own = root / "ckpt" / run / "config.json"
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
    run: str,
    root: Path,
    configs: Path,
    batches: dict[str, dict[str, Any]],
    sources: list[dict[str, Any]],
    smpl: SmplModel,
    dev: torch.device,
) -> dict[str, Any]:
    """The run's mesh and errors on every fixed record, from ``last.pt``."""
    model = build_model(model_config(run, root, configs)).to(dev)
    state = torch.load(
        root / "ckpt" / run / "last.pt", map_location=dev, weights_only=False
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
    """``{"q": ...}`` or ``{"note": why not}``, cached per checkpoint."""
    ckpt = args[0] / "ckpt" / run / "last.pt"
    if not ckpt.exists():
        return {"note": "no checkpoint pulled from Helma"}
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
        out: dict[str, Any] = {"q": run_meshes(run, *args)}
    except Exception as e:  # noqa: BLE001 - one broken run must not stop the page
        out = {"note": f"model could not be rebuilt: {e}"[:300]}
    sys.stdout.write(f"meshes {run}: {'ok' if 'q' in out else out['note']}\n")
    if "q" in out:  # a failure is retried next build, it may be our bug
        cache.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**out, "tag": tag}, separators=(",", ":")))
    return out


def board_data(
    root: Path,
    baselines: Path,
    configs: Path,
    stamp: str,
    squeue: Path | None,
) -> dict[str, Any]:
    """The live board's data with a data file per drawable row."""
    data = pb.page_data(root, baselines, stamp, squeue, configs)
    data.pop("curves", None)  # the per-row files carry full curves
    static = {label: folder for folder, label, _ in sb.STATIC_ROWS}
    best: dict[str, float] = {}
    for g in data["groups"]:
        for r in g["rows"]:
            if r["kind"] == "ours" and r["run"]:
                r["mid"] = r["run"]
            elif r["label"] in static:
                r["mid"] = r["label"]
            else:
                r["mid"] = None
            r["file"] = slug(r["mid"]) if r["mid"] else None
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
      <button type="button" id="theme" aria-label="switch light or dark mode"></button>
      <button type="button" id="dl" aria-label="download as one HTML file" title="download as one HTML file">⤓</button>
    </div>
  </div>
  <div class="tabs" role="tablist" aria-label="view">
    <button role="tab" id="tab-quant" data-tab="quant">Quantitative</button>
    <button role="tab" id="tab-qual" data-tab="qual">Qualitative</button>
  </div>
</header>
<main>
<section class="controls">
  <div class="seg" id="metric" role="group" aria-label="metric"></div>
  <div class="tools">
    <label><input type="checkbox" id="wide"> all metrics side by side</label>
    <label><input type="checkbox" id="hideRetrain"> hide rows to retrain</label>
    <label><input type="checkbox" id="hideStatic"> hide published pipelines</label>
    <span id="unit"></span>
  </div>
  <div class="ctl" id="ctl-quant">
    <fieldset class="checks" id="params"><legend>eval params</legend></fieldset>
    <fieldset class="checks" id="terms"><legend>loss terms</legend></fieldset>
    <div class="seg mini-seg" id="xaxis" role="group" aria-label="x axis"><button data-x="step">steps</button><button data-x="epoch">epochs</button></div>
  </div>
  <div class="ctl" id="ctl-qual">
    <label><input type="checkbox" id="gt"><i class="sw" style="background:var(--gtc)"></i>ground truth</label>
    <label><input type="checkbox" id="lidar"><i class="sw" style="background:var(--lidar)"></i>LiDAR returns</label>
    <label><input type="checkbox" id="cone"><i class="sw" style="background:var(--muted)"></i>camera cone and rays</label>
    <span class="hint">at most three rows open; a fourth closes the oldest</span>
  </div>
  <div class="queue" id="queue"></div>
</section>
<div class="legend"><span><i class="sw" style="background:var(--g-bg)"></i>best</span><span><i class="sw" style="background:var(--y-bg)"></i>second</span><span><i class="sw" style="background:var(--r-bg)"></i>third</span><span><i class="sw" style="background:var(--b-bg)"></i>beats every pipeline</span><span><i class="sw" style="background:var(--grey-bg)"></i>to retrain</span><span>· <span class="tag yes">✓ v2</span>pseudo-GT mesh on Waymo, <span class="tag no">✗ kp</span>keypoints only · click a row to open it · click a column to sort</span></div>
<div id="groups"></div>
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
/* the frozen bar: title row, then the two tabs across the full width */
header.bar{position:sticky;top:0;z-index:10;margin-inline:-12px;background:var(--panel);border-bottom:1px solid var(--rule);box-shadow:0 1px 6px rgba(0,0,0,.06)}
.r1{display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);align-items:center;gap:8px;padding:8px 14px}
.r1 h1{font-size:1.35rem;text-align:center;margin:0}
.when{font-size:.72rem;letter-spacing:.06em;color:var(--muted);font-family:"IBM Plex Mono",monospace;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.acts{display:flex;gap:6px;justify-content:flex-end}
.acts button{border:1px solid var(--rule);background:var(--ground);color:var(--ink);border-radius:8px;padding:0;font:inherit;font-size:1.05rem;line-height:1;cursor:pointer;width:36px;height:36px;display:grid;place-items:center;white-space:nowrap}
.acts button:disabled{opacity:.6;cursor:progress}
.acts button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.tabs{display:grid;grid-template-columns:1fr 1fr;border-top:1px solid var(--rule)}
.tabs button{border:0;border-bottom:3px solid transparent;background:var(--panel);color:var(--muted);padding:9px 8px 7px;font:inherit;font-size:.92rem;font-weight:600;cursor:pointer;min-height:42px}
.tabs button+button{border-left:1px solid var(--rule)}
.tabs button[aria-selected="true"]{color:var(--accent);border-bottom-color:var(--accent);background:var(--ground)}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-3px}
.controls{display:grid;gap:8px;padding:10px 0 4px;border-bottom:1px solid var(--rule)}
@media (max-width:560px){.r1{grid-template-columns:minmax(0,1fr) auto;grid-template-areas:"h a" "w w"}.r1 h1{grid-area:h;text-align:left;font-size:1.15rem}.acts{grid-area:a}.when{grid-area:w}.acts button{width:34px;height:34px}}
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
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:8px}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:8px;display:grid;gap:4px;min-width:0;align-content:start}
.card h3{margin:0;font:500 .68rem "IBM Plex Mono",monospace;overflow-wrap:anywhere}
.card .meta{font-size:.66rem;color:var(--muted)}.card .meta .warn{color:var(--r-ink)}
.card .plot{border:0}
.plot.img{aspect-ratio:1;width:100%}.plot.sc{height:240px}
body .card table.mt{table-layout:auto;width:100%}
body .card table.mt th,body .card table.mt td{padding:2px 4px;font-size:.68rem;letter-spacing:0;text-align:right}
body .card table.mt th{font-size:.56rem;border-top:0}
.notes{display:grid;gap:8px;padding:0 12px 12px;font-size:.78rem;color:var(--muted)}.notes b{color:var(--ink);font-weight:600}.notes p{margin:0;max-width:95ch}
"""

SCRIPT = r"""
{
const D = JSON.parse(document.getElementById("payload").textContent);
const AUTO_WIDE_PX = 800, MAX_QUAL = 3;
const M = Object.fromEntries(D.metrics.map(m => [m.key, m]));
const REC = ["mpjpe", "pa_mpjpe", "pve", "abs_mpjpe", "transl_err_m"];
const TABS = {quant: "quantitative", qual: "qualitative"};
const state = {tab: "quant", metric: "mpjpe", sort: {}, openGroups: [], hideRetrain: false, hideStatic: false, wide: null, queueOpen: false,
  openQ: [], openL: [], on: {}, terms: {}, x: "step", gt: true, lidar: true, cone: true};
try { Object.assign(state, JSON.parse(localStorage.getItem("board") || "{}")); } catch (e) {}
const fromHash = () => { const h = location.hash.slice(1); const t = Object.keys(TABS).find(k => TABS[k] === h); if (t) state.tab = t; };
fromHash();
D.metrics.forEach(m => { if (typeof state.on[m.key] !== "boolean") state.on[m.key] = true; });
if (!Array.isArray(state.openQ)) state.openQ = []; if (!Array.isArray(state.openL)) state.openL = [];
function save() { try { localStorage.setItem("board", JSON.stringify(state)); } catch (e) {} }

const esc = t => String(t).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const finite = v => v != null && Number.isFinite(v);
function isWide() { return state.wide === null ? window.innerWidth >= AUTO_WIDE_PX : state.wide; }
function fmt(key, v) { if (!finite(v)) return "–"; if (key === "transl_err_m") return v.toFixed(3); if (key === "map") return v.toFixed(2); return v.toFixed(1); }
function unit(key) { return key === "transl_err_m" ? "metres, lower is better" : key === "map" ? "3D box mAP, higher is better" : "mm, lower is better"; }
function ranks(rows, k, hi) { const valid = rows.map((r, i) => [i, r.v[k]]).filter(([i, v]) => finite(v) && !rows[i].retrain); valid.sort((a, b) => hi ? b[1] - a[1] : a[1] - b[1]); const out = {}; valid.slice(0, 3).forEach(([i], p) => out[i] = p); return out; }
function beats(rows, k, hi) { const ref = rows.filter(r => r.kind === "static" && finite(r.v[k])).map(r => r.v[k]); if (!ref.length) return new Set(); const bar = hi ? Math.max(...ref) : Math.min(...ref); const s = new Set(); rows.forEach((r, i) => { if (r.kind === "ours" && finite(r.v[k]) && (hi ? r.v[k] > bar : r.v[k] < bar)) s.add(i); }); return s; }
function splitName(label) { label = label.replace(/^ours · /, ""); let head = label, rest = ""; const cut = Math.min(...[label.indexOf(" ("), label.indexOf(", ")].filter(i => i > 0)); if (Number.isFinite(cut)) { head = label.slice(0, cut); rest = label.slice(cut).replace(/^[ ,(]+/, "").replace(/\)$/, ""); } if (head.length > 28) { const j = head.lastIndexOf(" · "); if (j > 8) { rest = head.slice(j + 3) + (rest ? " · " + rest : ""); head = head.slice(0, j); } } return [head, rest]; }
function splitTitle(t) { const i = t.indexOf(":"); if (i > 0) return [t.slice(0, i), t.slice(i + 1).trim()]; const j = t.indexOf(" ("); if (j > 0) return [t.slice(0, j), t.slice(j + 2).replace(/\)$/, "")]; return [t, ""]; }
function tag(r) { if (r.kind !== "ours" || r.labels == null) return ""; return r.labels === "" ? '<span class="tag no">✗ kp</span>' : `<span class="tag yes">✓ ${esc(r.labels)}</span>`; }
function nameCell(r) { const [head, rest] = splitName(r.label); const sub = [rest, r.note].filter(Boolean).join(" · "); return `${tag(r)}${esc(head)}${sub ? `<small>${esc(sub)}</small>` : ""}`; }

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
function base(extra) { return Object.assign({paper_bgcolor: css("--panel"), plot_bgcolor: css("--panel"), showlegend: false, font: {family: "IBM Plex Sans, system-ui, sans-serif", size: 10, color: css("--muted")}}, extra); }
function ax(extra) { return Object.assign({gridcolor: css("--rule"), linecolor: css("--rule"), zeroline: false, tickfont: {size: 9}, nticks: 4}, extra); }
function empty(el, text) { Plotly.purge(el); el.innerHTML = `<div class="empty">${esc(text)}</div>`; }
function grid(R, C, gx, gy) { const w = (1 - gx * (C - 1)) / C, h = (1 - gy * (R - 1)) / R; return (ri, ci) => ({x0: ci * (w + gx), y1: 1 - ri * (h + gy), w, h}); }

// ---------- quantitative
function epochOf(ep) {
  if (!ep || ep.length < 2) return null;
  return s => { let i = 1; while (i < ep.length - 1 && ep[i][0] < s) i++; const [s0, e0] = ep[i - 1], [s1, e1] = ep[i]; return s1 > s0 ? e0 + (e1 - e0) * (s - s0) / (s1 - s0) : e1; };
}
function lossFig(el, c) {
  const names = Object.keys(c.loss).filter(n => state.terms[n] !== false);
  if (!names.length) return empty(el, Object.keys(c.loss).length ? "no loss term checked" : "no train loss logged");
  const toX = state.x === "epoch" ? epochOf(c.epoch) : null;
  const C = Math.min(3, names.length), R = Math.ceil(names.length / C), at = grid(R, C, 0.07, 0.42 / Math.max(R, 1) * 0.5);
  el.style.height = (R * 105 + 30) + "px";
  const layout = base({margin: {l: 34, r: 4, t: 14, b: 20}, annotations: []}), tr = [];
  names.forEach((n, i) => {
    const ri = Math.floor(i / C), ci = i % C, g = at(ri, ci), k = i ? i + 1 : "", xa = "x" + k, ya = "y" + k, pts = c.loss[n];
    const ys = pts.map(p => p[1]), pos = ys.every(y => y > 0);
    layout["xaxis" + k] = ax({domain: [g.x0, g.x0 + g.w], anchor: ya, nticks: 3, showticklabels: ri === R - 1 || i + C >= names.length});
    layout["yaxis" + k] = ax({domain: [g.y1 - g.h, g.y1], anchor: xa, nticks: 3, type: pos ? "log" : "linear", exponentformat: "power"});
    layout.annotations.push({text: `<b>${esc(n)}</b>`, x: g.x0, y: g.y1, xref: "paper", yref: "paper", xanchor: "left", yanchor: "bottom", showarrow: false, font: {size: 9, color: css("--ink")}});
    tr.push({type: "scatter", mode: "lines", x: pts.map(p => toX ? toX(p[0]) : p[0]), y: ys, xaxis: xa, yaxis: ya, line: {color: css("--spark"), width: 1.4},
      hovertemplate: `${esc(n)} %{y:.4g}<br>${state.x} %{x:.${toX ? 2 : 0}f}<extra></extra>`});
  });
  Plotly.react(el, tr, layout, FLAT);
}
function evalFig(el, c) {
  const ms = D.metrics.filter(m => state.on[m.key]);
  if (!ms.length) return empty(el, "no eval param checked");
  if (!Object.keys(c.eval).length) return empty(el, "no evaluation logged");
  const toX = state.x === "epoch" ? epochOf(c.epoch) : null, R = D.splits.length, C = ms.length, at = grid(R, C, C > 4 ? 0.035 : 0.05, 0.09);
  const layout = base({margin: {l: 40, r: 6, t: 18, b: 22}, hovermode: "closest", annotations: []}), tr = [];
  let xmax = 0; Object.values(c.eval).forEach(p => p.forEach(q => xmax = Math.max(xmax, toX ? toX(q[0]) : q[0])));
  D.splits.forEach((s, ri) => ms.forEach((m, ci) => {
    const n = ri * C + ci + 1, k = n === 1 ? "" : n, xa = "x" + k, ya = "y" + k, g = at(ri, ci);
    layout["xaxis" + k] = ax({domain: [g.x0, g.x0 + g.w], anchor: ya, matches: n === 1 ? undefined : "x", showticklabels: ri === R - 1, range: [0, xmax || 1], nticks: 3});
    layout["yaxis" + k] = ax({domain: [g.y1 - g.h, g.y1], anchor: xa, nticks: 3, title: ci === 0 ? {text: s.short, font: {size: 10, color: css("--ink")}} : undefined});
    if (ri === 0) layout.annotations.push({text: `<b>${esc(m.label)}</b>`, x: g.x0 + g.w / 2, y: 1, xref: "paper", yref: "paper", yanchor: "bottom", showarrow: false, font: {size: 10, color: css("--ink")}});
    const key = s.tag + "_" + m.key, dec = m.key === "transl_err_m" ? 3 : m.key === "map" ? 2 : 1, pts = c.eval[key], ref = D.best_static[key];
    if (pts && pts.length) tr.push({type: "scatter", mode: pts.length > 1 ? "lines" : "markers", x: pts.map(p => toX ? toX(p[0]) : p[0]), y: pts.map(p => p[1]), xaxis: xa, yaxis: ya,
      line: {color: css("--spark"), width: 1.5}, marker: {color: css("--spark"), size: 5}, hovertemplate: `${esc(s.short)} ${esc(m.label)} %{y:.${dec}f}<br>${state.x} %{x:.${toX ? 2 : 0}f}<extra></extra>`});
    if (finite(ref)) tr.push({type: "scatter", mode: "lines", x: [0, xmax || 1], y: [ref, ref], xaxis: xa, yaxis: ya, line: {color: css("--muted"), width: 1, dash: "dash"},
      hovertemplate: `best published pipeline ${fmt(m.key, ref)}<extra></extra>`});
    if (!pts || !pts.length) layout.annotations.push({text: m.key === "pve" && s.tag === "W" ? "no mesh label" : "not logged", x: g.x0 + g.w / 2, y: g.y1 - g.h / 2, xref: "paper", yref: "paper", showarrow: false, font: {size: 9, color: css("--muted")}});
  }));
  Plotly.react(el, tr, layout, FLAT);
}
function mini(r) {
  const cells = ["<span></span>", ...D.metrics.map(m => `<span class="h">${esc(m.label)}</span>`)];
  D.splits.forEach(s => { cells.push(`<span class="s">${esc(s.short)}</span>`); D.metrics.forEach(m => cells.push(`<span class="v">${fmt(m.key, r.v[s.tag + "_" + m.key])}</span>`)); });
  return `<div class="mini">${cells.join("")}</div>`;
}
function foot(r) { let h = ""; if (r.retrain) h += `<div class="why">retrain: ${esc(r.retrain)}</div>`; if (r.footnote) h += `<div class="fn">${esc(r.footnote)}</div>`; if (r.run) h += `<div class="fn">run ${esc(r.run)}</div>`; return h; }
function fillQuant(box, r) {
  box.innerHTML = (isWide() ? "" : mini(r)) + (r.kind === "ours" && r.file
    ? `<div class="xgrid"><div><div class="ph">train loss terms · rolling median</div><div class="plot lossf"><div class="empty">loading…</div></div></div>`
      + `<div><div class="ph">validation · rows: sets · columns: eval params · dashed: best published pipeline</div><div class="plot evalf"><div class="empty">loading…</div></div></div></div>`
    : `<div class="fn">${r.kind === "static" ? "published pipeline: table values only, no training curves" : "reported numbers only"}</div>`) + foot(r);
  if (!(r.kind === "ours" && r.file)) return;
  load(r.file).then(d => {
    if (!box.isConnected) return;
    const lf = box.querySelector(".lossf"), ef = box.querySelector(".evalf");
    if (!d.curves) { empty(lf, "no metrics.jsonl mirrored"); empty(ef, "no metrics.jsonl mirrored"); return; }
    lf.innerHTML = ""; ef.innerHTML = ""; lossFig(lf, d.curves); evalFig(ef, d.curves);
  }).catch(e => { if (box.isConnected) box.querySelectorAll(".plot").forEach(p => empty(p, "could not load: " + e.message)); });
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
function imageFig(s, d, label) {
  const tr = [];
  if (d) { const q = project(s.K, xyz(d.verts, s.centre), 6); tr.push({type: "scatter", mode: "markers", x: q.u, y: q.v, marker: {size: 2.5, color: css("--s1"), opacity: 0.55}, name: label, hoverinfo: "name"}); }
  if (state.gt && s.kp2d.length) tr.push({type: "scatter", mode: "markers", x: s.kp2d.map(p => p[0]), y: s.kp2d.map(p => p[1]), name: "ground truth 2D joints", marker: {size: 7, color: "rgba(255,255,255,0.92)", line: {color: "#111", width: 1.5}}, hoverinfo: "name"});
  return [tr, base({images: [{source: s.image, xref: "x", yref: "y", x: 0, y: 0, sizex: 256, sizey: 256, xanchor: "left", yanchor: "top", layer: "below", sizing: "stretch"}],
    xaxis: {range: [0, 256], visible: false, constrain: "domain"}, yaxis: {range: [256, 0], visible: false, scaleanchor: "x"}, margin: {l: 0, r: 0, t: 0, b: 0}})];
}
// the camera sits at the origin of this frame (x right, y down, z forward):
// the crop's viewing cone, and a ray to the label's centre and to the
// predicted mesh's centre; the angle between the rays is the sideways
// error, the gap along them the depth error
function cone(s, d) {
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const pc = d ? (p => [mean(p.x), mean(p.y), mean(p.z)])(xyz(d.verts, s.centre)) : null;
  const far = 1.15 * Math.max(s.centre[2], pc ? pc[2] : 0, 1), K = s.K;
  const ray = (u, v) => [(u - K[0][2]) / K[0][0] * far, (v - K[1][2]) / K[1][1] * far, far];
  const c = [ray(0, 0), ray(256, 0), ray(256, 256), ray(0, 256)], x = [], y = [], z = [];
  const seg = (p, q) => { x.push(p[0], q[0], null); y.push(p[1], q[1], null); z.push(p[2], q[2], null); };
  c.forEach((p, i) => { seg([0, 0, 0], p); seg(p, c[(i + 1) % 4]); });
  const out = [{type: "scatter3d", mode: "lines", x, y, z, name: "camera cone (crop)", line: {color: css("--muted"), width: 2}, hoverinfo: "name"},
    {type: "scatter3d", mode: "markers", x: [0], y: [0], z: [0], name: "camera", marker: {size: 5, color: css("--ink"), symbol: "square"}, hoverinfo: "name"}];
  const toward = (p, name, color, dash) => { const k = far / p[2]; out.push({type: "scatter3d", mode: "lines", x: [0, p[0] * k], y: [0, p[1] * k], z: [0, far], name, line: {color, width: 3, dash}, hoverinfo: "name"}); };
  toward(s.centre, `ray to the label centre (${s.centre[2].toFixed(1)} m)`, css("--gtc"), "dash");
  if (pc) toward(pc, `ray to the predicted mesh centre (${pc[2].toFixed(1)} m)`, css("--s1"), "solid");
  return out;
}
function sceneFig(s, d, label) {
  const tr = [];
  if (d) { const p = xyz(d.verts, s.centre); tr.push({type: "mesh3d", x: p.x, y: p.y, z: p.z, i: FI, j: FJ, k: FK, name: label, color: css("--s1"), opacity: 0.55, hoverinfo: "name", lighting: {ambient: 0.55, diffuse: 0.7, specular: 0.05, roughness: 0.9}}); }
  if (state.gt) {
    if (s.gt_mesh) { const g = xyz(s.gt_mesh, s.centre); tr.push({type: "mesh3d", x: g.x, y: g.y, z: g.z, i: FI, j: FJ, k: FK, name: "ground truth mesh", color: css("--gtc"), opacity: 0.18, hoverinfo: "name"}); }
    const j = xyz(s.gt_joints, s.centre); tr.push({type: "scatter3d", mode: "markers", x: j.x, y: j.y, z: j.z, name: "ground truth joints", marker: {size: 3.5, color: css("--gtc"), symbol: "diamond"}, hoverinfo: "name"});
  }
  if (state.lidar && s.points) { const p = xyz(s.points, s.centre); tr.push({type: "scatter3d", mode: "markers", x: p.x, y: p.y, z: p.z, name: `LiDAR returns fed to the model (${s.n_points})`, marker: {size: 1.8, color: css("--lidar"), opacity: 0.9}, hoverinfo: "name"}); }
  if (state.cone) tr.push(...cone(s, d));
  const a = t => ({title: {text: t, font: {size: 9}}, color: css("--muted"), gridcolor: css("--rule"), zerolinecolor: css("--rule"), backgroundcolor: css("--panel"), showbackground: true, tickfont: {size: 8}, nticks: 4});
  return [tr, base({scene: {aspectmode: "data", xaxis: a("x right"), yaxis: a("y down"), zaxis: a("z forward"), camera: {up: {x: 0, y: -1, z: 0}, eye: {x: 0.6, y: -0.85, z: -2.9}}}, margin: {l: 0, r: 0, t: 0, b: 0}})];
}
function recTable(d) {
  const ks = REC.filter(k => state.on[k] !== false);
  return `<table class="mt"><thead><tr>${ks.map(k => `<th>${esc(M[k].label)}</th>`).join("")}</tr></thead><tbody><tr>${ks.map(k => `<td>${fmt(k, d && d.m[k])}</td>`).join("")}</tr></tbody></table>`;
}
function fillQual(box, r) {
  box.innerHTML = (isWide() ? "" : mini(r)) + (r.file ? `<div class="cards"><div class="empty">loading…</div></div>` : `<div class="fn">reported numbers only: nothing to draw</div>`) + foot(r);
  if (!r.file) return;
  Promise.all([load("shared.json"), load(r.file)]).then(([sh, d]) => {
    if (!box.isConnected) return;
    const host = box.querySelector(".cards");
    if (!d.q) { host.innerHTML = `<div class="empty">${esc(d.note || "no meshes")}</div>`; return; }
    faces(sh.faces);
    const all = sh.sources.flatMap(src => src.samples.map((s, i) => ({s, o: (d.q[src.id] || [])[i], set: src.name})));
    const label = splitName(r.label)[0];
    host.innerHTML = all.map(({s, o, set}) => {
      const gt = s.gt_mesh ? "SMPL label mesh" : "3D keypoints only, no mesh label";
      const warn = o && o.clipped ? '<span class="warn"> · mesh more than 32 m off-centre, clipped</span>' : "";
      return `<article class="card"><h3><b>${esc(set)}</b> ${esc(s.key)}</h3><div class="meta">${o && o.depth_m != null ? o.depth_m + " m away · " : ""}${s.n_points} returns · label: ${gt}${o ? "" : ' · <span class="warn">no prediction for this record</span>'}${warn}</div>`
        + `<div class="plot img"></div><div class="plot sc"></div>${recTable(o)}</article>`;
    }).join("");
    const cards = host.querySelectorAll(".card");
    all.forEach(({s, o}, i) => {
      const [ti, li] = imageFig(s, o, label), [ts, ls] = sceneFig(s, o, label);
      Plotly.react(cards[i].querySelector(".img"), ti, li, FLAT); Plotly.react(cards[i].querySelector(".sc"), ts, ls, CONFIG);
    });
  }).catch(e => { if (box.isConnected) box.querySelector(".cards").innerHTML = `<div class="empty">could not load: ${esc(e.message)}</div>`; });
}

// ---------- table
function openList() { return state.tab === "quant" ? state.openQ : state.openL; }
function toggle(id) {
  const L = openList(), i = L.indexOf(id);
  if (i >= 0) L.splice(i, 1); else { L.push(id); if (state.tab === "qual") while (L.length > MAX_QUAL) L.shift(); }
  save(); render();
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
function renderControls() {
  document.body.classList.toggle("t-quant", state.tab === "quant"); document.body.classList.toggle("t-qual", state.tab === "qual");
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === state.tab));
  const p = document.getElementById("params");
  p.innerHTML = "<legend>eval params</legend>" + D.metrics.map(m => `<label><input type="checkbox" data-k="${m.key}"${state.on[m.key] ? " checked" : ""}>${esc(m.label)}</label>`).join("");
  p.querySelectorAll("input").forEach(i => i.onchange = () => { state.on[i.dataset.k] = i.checked; save(); render(); });
  const t = document.getElementById("terms");
  t.innerHTML = "<legend>loss terms</legend>" + D.terms.map(n => `<label><input type="checkbox" data-k="${esc(n)}"${state.terms[n] !== false ? " checked" : ""}>${esc(n)}</label>`).join("");
  t.querySelectorAll("input").forEach(i => i.onchange = () => { state.terms[i.dataset.k] = i.checked; save(); render(); });
  document.querySelectorAll("#xaxis button").forEach(b => { b.setAttribute("aria-pressed", b.dataset.x === state.x); b.onclick = () => { state.x = b.dataset.x; save(); render(); }; });
}
function render() {
  const wide = isWide(); document.body.classList.toggle("wide", wide); document.getElementById("wide").checked = wide;
  document.getElementById("stamp").textContent = D.stamp;
  document.getElementById("unit").textContent = wide ? "mm unless stated; transl in m; mAP higher is better" : unit(state.metric);
  renderControls();
  const seg = document.getElementById("metric"); seg.innerHTML = "";
  D.metrics.forEach(m => { const b = document.createElement("button"); b.textContent = m.label; b.setAttribute("aria-pressed", m.key === state.metric); b.onclick = () => { state.metric = m.key; save(); render(); }; seg.appendChild(b); });
  const q = document.getElementById("queue"); q.innerHTML = queueHtml(); const qt = document.getElementById("qtog"); if (qt) qt.onclick = () => { state.queueOpen = !state.queueOpen; save(); render(); };
  const host = document.getElementById("groups");
  host.querySelectorAll(".js-plotly-plot").forEach(p => Plotly.purge(p)); host.innerHTML = "";
  const cols = wide ? D.splits.flatMap(s => D.metrics.map(m => ({k: s.tag + "_" + m.key, hi: m.higher, label: m.label}))) : D.splits.map(s => ({k: s.tag + "_" + state.metric, hi: M[state.metric].higher, label: s.short}));
  const open = openList(), fills = [];
  D.groups.forEach((g, gi) => {
    let rows = g.rows.map((r, i) => ({...r, i}));
    if (state.hideRetrain) rows = rows.filter(r => !r.retrain);
    if (state.hideStatic) rows = rows.filter(r => r.kind !== "static");
    if (!rows.length) return;
    const sortKey = state.sort[gi], sc = cols.find(c => c.k === sortKey);
    if (sc) rows.sort((a, b) => { const x = a.v[sc.k], y = b.v[sc.k]; if (!finite(x)) return 1; if (!finite(y)) return -1; return sc.hi ? y - x : x - y; });
    const rk = Object.fromEntries(cols.map(c => [c.k, ranks(rows, c.k, c.hi)])), bl = Object.fromEntries(cols.map(c => [c.k, beats(rows, c.k, c.hi)]));
    const det = document.createElement("details"); det.className = "grp";
    const anyOpen = rows.some(r => open.includes(gi + ":" + r.i));
    det.open = gi === 0 || state.openGroups.includes(gi) || anyOpen;
    const [th, tsub] = splitTitle(g.title);
    let h = `<summary><span class="t">${esc(th)}${tsub ? `<small>${esc(tsub)}</small>` : ""}</span><span class="n">${rows.length} rows</span></summary><p class="desc">${esc(g.desc)}</p><div class="wrap"><table><thead>`;
    if (wide) h += "<tr><th></th>" + D.splits.map(s => `<th class="split" colspan="${D.metrics.length}">${esc(s.short)}</th>`).join("") + "</tr>";
    h += "<tr><th>method</th>" + cols.map(c => `<th><button data-k="${c.k}">${esc(c.label)}${sortKey === c.k ? ' <span class="dir">▾</span>' : ""}</button></th>`).join("") + "</tr></thead><tbody>";
    let prev = null;
    rows.forEach((r, i) => {
      const div = prev === "static" && r.kind === "ours" ? " divider" : ""; prev = r.kind;
      const id = gi + ":" + r.i, isOpen = open.includes(id);
      h += `<tr class="row ${r.kind}${div}${r.retrain ? " retrain" : ""}${isOpen ? " open" : ""}" data-id="${id}" tabindex="0" role="button" aria-expanded="${isOpen}"><td class="name">${nameCell(r)}</td>`;
      cols.forEach(c => { const p = rk[c.k][i]; const cls = p != null ? ["g", "y", "r"][p] : (bl[c.k].has(i) ? "b" : ""); h += `<td class="${cls}">${fmt(c.k.slice(2), r.v[c.k])}</td>`; });
      h += "</tr>";
      if (isOpen) { h += `<tr class="xp"><td colspan="${cols.length + 1}"><div class="xbox" data-x="${id}"></div></td></tr>`; fills.push([id, r]); }
    });
    det.innerHTML = h + "</tbody></table></div>"; host.appendChild(det);
    det.addEventListener("toggle", () => { const og = new Set(state.openGroups); det.open ? og.add(gi) : og.delete(gi); state.openGroups = [...og]; save(); });
    det.querySelectorAll("tr.row").forEach(tr => { tr.onclick = () => toggle(tr.dataset.id); tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(tr.dataset.id); } }; });
    det.querySelectorAll("th button").forEach(b => b.onclick = e => { e.stopPropagation(); state.sort[gi] = state.sort[gi] === b.dataset.k ? null : b.dataset.k; save(); render(); });
  });
  fills.forEach(([id, r]) => { const box = host.querySelector(`.xbox[data-x="${id}"]`); if (box) (state.tab === "quant" ? fillQuant : fillQual)(box, r); });
  document.getElementById("schedBody").innerHTML = D.schedule.map(s => `<tr><td class="b">${esc(s.block)}</td><td>${esc(s.runs)}<br><small style="color:var(--muted)">${esc(s.sched)} · ${esc(s.why)}</small></td></tr>`).join("");
  document.getElementById("schedN").textContent = D.schedule.length + " blocks";
}

document.querySelectorAll(".tabs button").forEach(b => b.onclick = () => { state.tab = b.dataset.tab; save(); history.replaceState(null, "", "#" + TABS[state.tab]); render(); });
window.addEventListener("hashchange", () => { fromHash(); render(); });
for (const id of ["hideRetrain", "hideStatic", "gt", "lidar", "cone"]) { const el = document.getElementById(id); el.checked = state[id]; el.onchange = () => { state[id] = el.checked; save(); render(); }; }
document.getElementById("wide").onchange = e => { state.wide = e.target.checked; save(); render(); };
let lastAuto = window.innerWidth >= AUTO_WIDE_PX;
window.addEventListener("resize", () => { const now = window.innerWidth >= AUTO_WIDE_PX; if (now !== lastAuto) { lastAuto = now; if (state.wide === null) render(); } });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
const themeWatch = new MutationObserver(render);
themeWatch.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
// light / dark: follows the viewer until switched, then remembered
const themeBtn = document.getElementById("theme");
function effectiveDark() { const t = document.documentElement.dataset.theme; return t ? t === "dark" : matchMedia("(prefers-color-scheme: dark)").matches; }
function labelTheme() { const dark = effectiveDark(); themeBtn.textContent = dark ? "☀" : "☾"; themeBtn.title = dark ? "light mode" : "dark mode"; themeBtn.setAttribute("aria-pressed", dark); }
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
render();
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
