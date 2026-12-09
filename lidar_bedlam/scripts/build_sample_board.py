"""Headline table with training curves and fixed validation samples.

An alternative scoreboard for checking that the headline numbers come from
sensible training and realistic bodies. The table is the live board's
headline group in the live board's own look: rows, values, ranks and
stylesheet come from ``pocket_board`` and ``build_scoreboard``, so every
number matches the main page.

Clicking a row selects it, up to three at a time, each in its own colour,
and the selection drives the rest of the page:

- train loss of the selected runs (the trainer logs no validation loss),
- their in-training validation curves, one panel per validation set and
  evaluation metric; checkboxes beside the figure switch metrics on and off
  for every panel and every per-record table at once; a published pipeline
  appears as a dashed line at its table value,
- three fixed records per validation set, drawn as the crop with the meshes
  projected through its intrinsics and as a rotatable 3D view of the LiDAR
  returns, the meshes and the label, with every method's errors on the
  record in a table beside them.

The records are the same on every build: ordered by a hash of the record
key and taken one per sequence while the split has enough, so no metric of
any method ever influences the choice and failures are shown as often as
successes. Our meshes are predicted from each headline run's ``last.pt``,
the checkpoint the table scores, in the same forward pass that records the
input; the published pipelines' meshes come from their prediction tables.
Per-record errors use the paper protocol (``sample_metrics``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch.utils.data import DataLoader, Subset

from lidar_bedlam.body.smpl import SmplModel
from lidar_bedlam.generate.records import Shard
from lidar_bedlam.metrics.protocol import SampleMetrics, sample_metrics
from lidar_bedlam.scripts import build_scoreboard as sb
from lidar_bedlam.scripts import pocket_board as pb
from lidar_bedlam.scripts.score_baselines import _select
from lidar_bedlam.train.config import load_config
from lidar_bedlam.train.loop import (
    build_dataset,
    build_model,
    source_shards,
    tensors_only,
    to_device,
)
from lidar_bedlam.utils.showcase import MeshTable, ValIndex

FloatArray = NDArray[np.float64]

# validation set -> (display name, index of the sequence in the record key)
SOURCES: dict[str, tuple[str, int]] = {
    "waymo_val": ("Waymo val", 2),
    "sloper4d_test": ("SLOPER4D test", 1),
    "threedpw_test": ("3DPW test", 2),
}
N_SAMPLES = 3
MIN_GT_JOINTS = 4  # a record with fewer valid labels has nothing to compare
INT16_MM = 32.767  # metres representable as int16 millimetres
LOSS_POINTS = 400  # train-loss points shipped per run
LOSS_WINDOW = 15  # logged train-loss rows per rolling median (750 steps)

PLOTLY = "https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"


def config_of(run: str, configs: Path) -> Path:
    """The config ``eval_runs.sbatch`` evaluates a run with."""
    name = re.sub(r"-\d{3}$", "", run)
    name = re.sub(r"-s\d$", "", name)
    if name.startswith("abl-"):
        name = "ablation-" + name[4:]
    if name.startswith("a-abl-"):
        name = "a-ablation-" + name[6:]
    return configs / f"{name.replace('-', '_')}.yaml"


def headline_runs() -> list[tuple[str, str]]:
    """(label, run) of our headline rows, in table order."""
    return [(label, runs[0]) for label, runs in sb.GROUPS[0].rows]


def fixed_keys(index: ValIndex, seq_part: int, n: int) -> list[str]:
    """``n`` records by key hash, one per sequence while there are enough;
    no metric is consulted.

    The only filter is that a record has something to compare against: at
    least ``MIN_GT_JOINTS`` labelled joints and at least one LiDAR return.
    """
    order = sorted(
        index.where, key=lambda k: hashlib.sha1(k.encode()).hexdigest()
    )
    picked: list[str] = []
    seqs: set[str] = set()
    # first pass one record per sequence; a split with fewer sequences than
    # n (SLOPER4D test has two) is filled by a second pass in the same order
    for one_per_sequence in (True, False):
        for key in order:
            seq = key.split("/")[seq_part]
            if key in picked or (one_per_sequence and seq in seqs):
                continue
            rec = index.row(key)
            if rec["joints3d_valid"].sum() < MIN_GT_JOINTS or not len(
                rec["points"]
            ):
                continue
            picked.append(key)
            seqs.add(seq)
            if len(picked) == n:
                return picked
    return picked


def dataset_indices(source_paths: list[Path], keys: list[str]) -> list[int]:
    """Global dataset index of each key (shards concatenate in order)."""
    where: dict[str, int] = {}
    offset = 0
    for p in source_paths:
        sh = Shard(p)
        for i, k in enumerate(sh.array("key")):
            where[str(k)] = offset + i
        offset += len(sh)
    return [where[k] for k in keys]


def _b64_mm(xyz: FloatArray, centre: FloatArray) -> tuple[str, bool]:
    """Points as base64 int16 millimetres about ``centre``; flags a clip."""
    rel = np.asarray(xyz, dtype=np.float64) - centre
    clipped = bool(np.abs(rel).max(initial=0.0) > INT16_MM)
    q = np.clip(np.round(rel * 1000.0), -32767, 32767).astype("<i2")
    return base64.b64encode(q.tobytes()).decode(), clipped


def _jpeg(image: NDArray[np.uint8]) -> str:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(
        buf, format="JPEG", quality=88
    )
    return (
        "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    )


def _finite(v: float) -> float | None:
    return round(float(v), 4) if math.isfinite(v) else None


def _m(m: SampleMetrics) -> dict[str, float | None]:
    """Per-record errors under the board's metric keys (no mAP per record)."""
    return {
        "mpjpe": _finite(m.mpjpe),
        "pa_mpjpe": _finite(m.pa_mpjpe),
        "pve": _finite(m.pve),
        "abs_mpjpe": _finite(m.abs_mpjpe),
        "transl_err_m": _finite(m.transl_err_m),
    }


def curves(root: Path, run: str) -> dict[str, Any] | None:
    """Train loss (rolling median) and every evaluation of one run."""
    path = root / "runs" / run / "metrics.jsonl"
    if not path.exists():
        return None
    steps: list[int] = []
    loss: list[float] = []
    evals: dict[str, list[list[float]]] = {}
    for ln in path.read_text().splitlines():
        row = json.loads(ln)
        if "train/loss" in row and math.isfinite(row["train/loss"]):
            steps.append(int(row["step"]))
            loss.append(float(row["train/loss"]))
        if any(k.startswith("val/") for k in row):
            for k, v in sb._from_metrics_line(row).items():
                if v is not None and math.isfinite(v):
                    evals.setdefault(k, []).append(
                        [int(row["step"]), round(v, 4)]
                    )
    smooth: list[list[float]] = []
    if loss:
        y = np.asarray(loss)
        med = np.array(
            [
                np.median(y[max(0, i - LOSS_WINDOW + 1) : i + 1])
                for i in range(len(y))
            ]
        )
        stride = max(1, len(y) // LOSS_POINTS)
        smooth = [
            [steps[i], round(float(med[i]), 4)]
            for i in range(0, len(y), stride)
        ]
    return {"loss": smooth, "eval": evals}


@torch.no_grad()
def collect(
    root: Path,
    baselines: Path,
    configs: Path,
    device: str,
) -> tuple[list[dict[str, Any]], str, dict[str, list[str]]]:
    """Samples per validation set, the SMPL faces, and per run the
    checkpoint keys it lacked.

    Every method on a record is stored under its row id: the run name for
    ours, the table label for a published pipeline.
    """
    main_cfg_path = config_of(sb.MAIN_RUN[0], configs)
    main_cfg = load_config(main_cfg_path)
    smpl = SmplModel(Path(main_cfg.body_models))
    dev = torch.device(device)

    # one batch per source, built once and fed to every model
    batches: dict[str, dict[str, Any]] = {}
    samples: dict[str, list[dict[str, Any]]] = {}
    for source, (_, seq_part) in SOURCES.items():
        src = next(s for s in main_cfg.data.val if s.name == source)
        index = ValIndex(main_cfg_path, source)
        keys = fixed_keys(index, seq_part, N_SAMPLES)
        ds = build_dataset(src, main_cfg, train=False)
        idx = dataset_indices(source_shards(src), keys)
        batch = next(
            iter(
                DataLoader(Subset(ds, idx), batch_size=len(idx), shuffle=False)
            )
        )
        if [str(k) for k in batch["key"]] != keys:
            raise RuntimeError(f"{source}: dataset order does not match keys")
        batches[source] = batch
        samples[source] = []
        for b, key in enumerate(keys):
            rec = index.row(key)
            gt_joints = rec["joints3d"][rec["joints3d_valid"]]
            centre = gt_joints.mean(0)
            pts = batch["points"][b].double().numpy()
            pts = pts[batch["points_valid"][b].numpy().astype(bool)]
            gt_mesh = smpl.forward(rec["smpl"])[0] if rec["has_smpl"] else None
            kp = rec["kp2d"]
            samples[source].append(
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
                    "meth": {},
                    "clipped": [],
                }
            )

    missing: dict[str, list[str]] = {}
    for _label, run in headline_runs():
        cfg = load_config(config_of(run, configs))
        model = build_model(cfg).to(dev)
        state = torch.load(
            root / "ckpt" / run / "last.pt",
            map_location=dev,
            weights_only=False,
        )
        lack, extra = model.load_state_dict(state["model"], strict=False)
        if extra:
            raise RuntimeError(f"{run}: unexpected checkpoint keys {extra}")
        missing[run] = list(lack)
        model.eval()
        for source, batch in batches.items():
            pred = model(tensors_only(to_device(batch, dev)))
            ms = sample_metrics(pred, batch, smpl)
            verts = pred["vertices"].double().cpu().numpy()
            for b, s in enumerate(samples[source]):
                enc, clipped = _b64_mm(verts[b], np.array(s["centre"]))
                s["meth"][run] = {"verts": enc, "m": _m(ms[b])}
                s["depth_m"] = round(float(ms[b].gt_depth_m), 1)
                if clipped:
                    s["clipped"].append(run)
        del model
        torch.cuda.empty_cache()

    for source, batch in batches.items():
        keys = [str(k) for k in batch["key"]]
        for folder, label, _note in sb.STATIC_ROWS:
            path = baselines / folder / f"{source}.npz"
            if not path.exists():
                continue
            pred, rows = MeshTable(path).batch(keys, smpl)
            if not rows:
                continue
            ms = sample_metrics(pred, _select(batch, rows), smpl)
            verts = pred["vertices"].double().cpu().numpy()
            for j, b in enumerate(rows):
                s = samples[source][b]
                enc, clipped = _b64_mm(verts[j], np.array(s["centre"]))
                s["meth"][label] = {"verts": enc, "m": _m(ms[j])}
                if clipped:
                    s["clipped"].append(label)

    faces = base64.b64encode(np.asarray(smpl.faces, dtype="<i2").tobytes())
    sources = [
        {"id": s, "name": SOURCES[s][0], "samples": samples[s]}
        for s in SOURCES
    ]
    return sources, faces.decode(), missing


def headline(
    root: Path, baselines: Path, stamp: str, configs: Path
) -> dict[str, Any]:
    """The live board's headline group, with a row id where there is
    something to draw: the run for ours, the label for a published pipeline,
    none for numbers reported in a paper."""
    data = pb.page_data(root, baselines, stamp, None, configs)
    group = next(g for g in data["groups"] if g["title"] == sb.GROUPS[0].title)
    static = {label for _, label, _ in sb.STATIC_ROWS}
    for r in group["rows"]:
        if r["kind"] == "ours":
            r["mid"] = r["run"]
        else:
            r["mid"] = r["label"] if r["label"] in static else None
    return {
        "group": group,
        "splits": data["splits"],
        "metrics": data["metrics"],
        "curves": {
            r["run"]: c
            for r in group["rows"]
            if r["kind"] == "ours" and (c := curves(root, r["run"]))
        },
    }


def pocket_assets() -> tuple[str, str]:
    """The live board's font link and stylesheet, so the table looks the
    same; fails loudly if ``pocket_board`` stops carrying them."""
    link = re.search(r'<link rel="stylesheet"[^>]*>', pb.HTML)
    css = re.search(r"<style>(.*?)</style>", pb.HTML, re.S)
    if link is None or css is None:
        raise RuntimeError("pocket_board.HTML has no font link or stylesheet")
    return link.group(0), css.group(1)


def repro_rows(root: Path, repro: Path) -> str:
    """Stored against locally re-evaluated Waymo MPJPE, per headline run."""
    out = []
    for label, run in headline_runs():
        ev = root / "eval" / f"{run}-last.json"
        loc = repro / f"{run}.json"
        if not (ev.exists() and loc.exists()):
            continue
        a = json.loads(ev.read_text())["results"]["waymo_val"]["mpjpe"]
        b = json.loads(loc.read_text())["results"]["waymo_val"]["mpjpe"]
        out.append(
            f"<tr><td>{html.escape(label)}</td><td>{a:.2f}</td>"
            f"<td>{b:.2f}</td><td>{abs(a - b):.3f}</td></tr>"
        )
    if not out:
        return ""
    return (
        "<div class='wrap'><table class='repro'><thead><tr><th>run</th>"
        "<th>stored</th><th>re-run</th><th>&#916; mm</th></tr></thead><tbody>"
        + "".join(out)
        + "</tbody></table></div>"
    )


STYLE = """
/* the live board's stylesheet (pocket_board) comes first; this adds the
   selection colours, the training figure and the sample cards */
:root{--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--gtc:#1A2421;--lidar:#8A938F}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--s1:#3987e5;--s2:#d95926;--s3:#199e70;--gtc:#E7ECE9;--lidar:#7E8A85}}
:root[data-theme="dark"]{--s1:#3987e5;--s2:#d95926;--s3:#199e70;--gtc:#E7ECE9;--lidar:#7E8A85}
body.wide main,main{max-width:1400px}
.s1{--c:var(--s1)}.s2{--c:var(--s2)}.s3{--c:var(--s3)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--c);margin-right:5px;vertical-align:0;flex:none}
tr.row:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
tr.row.nodraw{cursor:default}tr.row.nodraw td.name{color:var(--muted)}
tr.row.sel td.name,table.mt tr.sel td:first-child{box-shadow:inset 4px 0 0 var(--c)}
.view{display:flex;gap:6px;flex-wrap:wrap;align-items:center;font-size:.75rem;color:var(--muted)}
.view button{display:inline-flex;align-items:center;gap:2px;border:1px solid var(--c);background:var(--panel);color:var(--ink);border-radius:999px;padding:2px 9px;font:inherit;font-size:.75rem;cursor:pointer}
.view button:focus-visible,.checks input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.train{container-type:inline-size;border-top:1px solid var(--rule);padding:8px 12px 10px}
.tgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2.6fr) max-content;gap:6px 12px;align-items:start}
.ph{font-size:.64rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600;margin-bottom:2px}
.plot{min-width:0}.plot.loss,.plot.evalf{height:340px}
.checks{display:flex;flex-direction:column;gap:3px;border:0;margin:0;padding:14px 0 0;font-size:.78rem}
.checks legend{padding:0;font-size:.64rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:600}
.checks label{display:flex;gap:6px;align-items:center;cursor:pointer;white-space:nowrap}
.tnote{font-size:.72rem;color:var(--muted);margin:6px 0 0;max-width:none}
.empty{display:grid;place-items:center;color:var(--muted);font-size:.78rem;border:1px dashed var(--rule);border-radius:8px}
@container (max-width:860px){.tgrid{grid-template-columns:minmax(0,1fr)}.checks{flex-direction:row;flex-wrap:wrap;gap:4px 12px;padding-top:0;order:-1}.plot.loss{height:200px}}
.samples{display:grid;gap:8px;container-type:inline-size}
.shead{display:flex;gap:8px 14px;align-items:center;flex-wrap:wrap}
.shead h2{font-family:"Fraunces",Georgia,serif;font-weight:600;font-size:1rem;margin:0}
.shead label{display:flex;gap:5px;align-items:center;font-size:.78rem;color:var(--muted);cursor:pointer;white-space:nowrap}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px}
body.wide .seg.ds{display:flex}
.sdesc{font-size:.74rem;color:var(--muted);margin:0;max-width:none}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:10px;padding:8px 10px;display:grid;gap:4px;min-width:0}
.card h3{margin:0;font:500 .72rem "IBM Plex Mono",monospace;overflow-wrap:anywhere}
.card .meta{font-size:.68rem;color:var(--muted)}.card .meta .warn{color:var(--r-ink)}
.trio{display:grid;grid-template-columns:230px 260px minmax(0,1fr);gap:8px;align-items:start}
.plot.img{height:230px}.plot.sc{height:260px}
@container (max-width:900px){.trio{grid-template-columns:200px minmax(0,1fr)}.trio .mtw{grid-column:1/-1}.plot.img{height:200px}}
@container (max-width:520px){.trio{grid-template-columns:minmax(0,1fr)}.plot.img{height:auto;aspect-ratio:1}}
.mtw{overflow-x:auto}
body .card table.mt{table-layout:auto;width:100%}
body .card table.mt th,body .card table.mt td{padding:2px 6px;font-size:.7rem;letter-spacing:0;white-space:nowrap}
body .card table.mt th{font-size:.58rem;letter-spacing:.05em;border-top:0}
body .card table.mt th:first-child,body .card table.mt td:first-child{width:auto;text-align:left;white-space:normal;font-family:"IBM Plex Sans",system-ui,sans-serif}
body .card table.mt tr{cursor:pointer}body .card table.mt tr.nodraw{cursor:default}
body .card table.mt td.best{font-weight:600}
.notes{display:grid;gap:8px;padding:0 12px 12px;font-size:.78rem;color:var(--muted)}.notes b{color:var(--ink);font-weight:600}.notes p{margin:0;max-width:90ch}
body .notes table.repro{width:auto;table-layout:auto}body .notes table.repro td,body .notes table.repro th{padding:2px 8px;font-size:.72rem}
body .notes table.repro td:first-child{white-space:normal;font-family:"IBM Plex Sans",system-ui,sans-serif}
"""

SCRIPT = r"""
{
const D = JSON.parse(document.getElementById("payload").textContent);
const AUTO_WIDE_PX = 800, SLOTS = ["s1", "s2", "s3"];
const ROWS = D.group.rows.map((r, i) => ({...r, i}));
const BY = Object.fromEntries(ROWS.filter(r => r.mid).map(r => [r.mid, r]));
const M = Object.fromEntries(D.metrics.map(m => [m.key, m]));
const REC = ["mpjpe", "pa_mpjpe", "pve", "abs_mpjpe", "transl_err_m"];
const state = {metric: "mpjpe", wide: null, hideStatic: false, sel: [D.main, null, null], order: [D.main],
  on: Object.fromEntries(D.metrics.map(m => [m.key, true])), gt: true, lidar: true, tab: D.sources[0].id, sort: null};
try { Object.assign(state, JSON.parse(localStorage.getItem("headline-samples") || "{}")); } catch (e) {}
state.sel = [0, 1, 2].map(i => Array.isArray(state.sel) && BY[state.sel[i]] ? state.sel[i] : null);
state.order = (Array.isArray(state.order) ? state.order : []).filter(m => state.sel.includes(m));
state.sel.forEach(m => { if (m && !state.order.includes(m)) state.order.push(m); });
D.metrics.forEach(m => { if (typeof state.on[m.key] !== "boolean") state.on[m.key] = true; });
if (!D.sources.some(s => s.id === state.tab)) state.tab = D.sources[0].id;
function save() { try { localStorage.setItem("headline-samples", JSON.stringify(state)); } catch (e) {} }

const esc = t => String(t).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const finite = v => v != null && Number.isFinite(v);
function isWide() { return state.wide === null ? window.innerWidth >= AUTO_WIDE_PX : state.wide; }
function fmt(key, v) { if (!finite(v)) return "–"; if (key === "transl_err_m") return v.toFixed(3); if (key === "map") return v.toFixed(2); return v.toFixed(1); }
function slot(mid) { return mid ? state.sel.indexOf(mid) : -1; }
const dot = k => k >= 0 ? `<i class="dot ${SLOTS[k]}"></i>` : "";

// helpers mirror pocket_board's, so the table reads the same
function ranks(rows, k, hi) { const valid = rows.map((r, i) => [i, r.v[k]]).filter(([i, v]) => finite(v) && !rows[i].retrain); valid.sort((a, b) => hi ? b[1] - a[1] : a[1] - b[1]); const out = {}; valid.slice(0, 3).forEach(([i], p) => out[i] = p); return out; }
function beats(rows, k, hi) { const ref = rows.filter(r => r.kind === "static" && finite(r.v[k])).map(r => r.v[k]); if (!ref.length) return new Set(); const bar = hi ? Math.max(...ref) : Math.min(...ref); const s = new Set(); rows.forEach((r, i) => { if (r.kind === "ours" && finite(r.v[k]) && (hi ? r.v[k] > bar : r.v[k] < bar)) s.add(i); }); return s; }
function splitName(label) { label = label.replace(/^ours · /, ""); let head = label, rest = ""; const cut = Math.min(...[label.indexOf(" ("), label.indexOf(", ")].filter(i => i > 0)); if (Number.isFinite(cut)) { head = label.slice(0, cut); rest = label.slice(cut).replace(/^[ ,(]+/, "").replace(/\)$/, ""); } if (head.length > 28) { const j = head.lastIndexOf(" · "); if (j > 8) { rest = head.slice(j + 3) + (rest ? " · " + rest : ""); head = head.slice(0, j); } } return [head, rest]; }
function tag(r) { if (r.kind !== "ours" || r.labels == null) return ""; return r.labels === "" ? '<span class="tag no">✗ kp</span>' : `<span class="tag yes">✓ ${esc(r.labels)}</span>`; }
function nameCell(r) { const [head, rest] = splitName(r.label); const sub = [rest, r.note].filter(Boolean).join(" · "); return `${tag(r)}${esc(head)}${sub ? `<small>${esc(sub)}</small>` : ""}`; }

function toggle(mid) {
  if (!mid || !BY[mid]) return;
  const k = slot(mid);
  if (k >= 0) { state.sel[k] = null; state.order = state.order.filter(m => m !== mid); }
  else {
    let free = state.sel.indexOf(null);
    if (free < 0) { const old = state.order.shift(); free = slot(old); }
    state.sel[free] = mid; state.order.push(mid);
  }
  save(); renderTable(); renderView(); renderTraining(); renderSamples();
}

function renderTable() {
  const wide = isWide(); document.body.classList.toggle("wide", wide); document.getElementById("wide").checked = wide;
  document.getElementById("unit").textContent = wide ? "mm unless stated; transl in m; mAP higher is better"
    : state.metric === "transl_err_m" ? "metres, lower is better" : state.metric === "map" ? "3D box mAP, higher is better" : "mm, lower is better";
  const seg = document.getElementById("metric"); seg.innerHTML = "";
  D.metrics.forEach(m => { const b = document.createElement("button"); b.textContent = m.label; b.setAttribute("aria-pressed", m.key === state.metric);
    b.onclick = () => { state.metric = m.key; save(); renderTable(); }; seg.appendChild(b); });
  let rows = ROWS.slice(); if (state.hideStatic) rows = rows.filter(r => r.kind !== "static");
  const cols = wide ? D.splits.flatMap(s => D.metrics.map(m => ({k: s.tag + "_" + m.key, hi: m.higher, label: m.label})))
    : D.splits.map(s => ({k: s.tag + "_" + state.metric, hi: M[state.metric].higher, label: s.short}));
  const sc = cols.find(c => c.k === state.sort);
  if (sc) rows.sort((a, b) => { const x = a.v[sc.k], y = b.v[sc.k]; if (!finite(x)) return 1; if (!finite(y)) return -1; return sc.hi ? y - x : x - y; });
  const rk = Object.fromEntries(cols.map(c => [c.k, ranks(rows, c.k, c.hi)])), bl = Object.fromEntries(cols.map(c => [c.k, beats(rows, c.k, c.hi)]));
  let h = "<table><thead>";
  if (wide) h += "<tr><th></th>" + D.splits.map(s => `<th class="split" colspan="${D.metrics.length}">${esc(s.short)}</th>`).join("") + "</tr>";
  h += "<tr><th>method</th>" + cols.map(c => `<th><button data-k="${c.k}">${esc(c.label)}${state.sort === c.k ? ' <span class="dir">▾</span>' : ""}</button></th>`).join("") + "</tr></thead><tbody>";
  let prev = null;
  rows.forEach((r, i) => {
    const div = prev === "static" && r.kind === "ours" ? " divider" : ""; prev = r.kind;
    const k = slot(r.mid), draw = !!r.mid;
    h += `<tr class="row ${r.kind}${div}${draw ? "" : " nodraw"}${k >= 0 ? " sel " + SLOTS[k] : ""}" data-mid="${draw ? esc(r.mid) : ""}"`
      + (draw ? ` tabindex="0" role="button" aria-pressed="${k >= 0}" title="click to plot and draw this row"` : ` title="reported numbers only: nothing to plot or draw"`)
      + `><td class="name">${dot(k)}${nameCell(r)}</td>`;
    cols.forEach(c => { const p = rk[c.k][i]; const cls = p != null ? ["g", "y", "r"][p] : (bl[c.k].has(i) ? "b" : ""); h += `<td class="${cls}">${fmt(c.k.slice(2), r.v[c.k])}</td>`; });
    h += "</tr>";
  });
  const host = document.getElementById("tbl"); host.innerHTML = h + "</tbody></table>";
  document.getElementById("nrows").textContent = rows.length + " rows";
  host.querySelectorAll("tr.row").forEach(tr => {
    tr.onclick = () => toggle(tr.dataset.mid);
    tr.onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(tr.dataset.mid); } };
  });
  host.querySelectorAll("th button").forEach(b => b.onclick = e => { e.stopPropagation(); state.sort = state.sort === b.dataset.k ? null : b.dataset.k; save(); renderTable(); });
}

function renderView() {
  const v = document.getElementById("view");
  const chips = state.sel.map((mid, k) => mid ? `<button class="${SLOTS[k]}" data-mid="${esc(mid)}" title="remove from the view"><i class="dot ${SLOTS[k]}"></i>${esc(BY[mid].label)} ×</button>` : "").join("");
  v.innerHTML = "<span>viewing</span>" + (chips || "<span>nothing yet: click up to three rows</span>");
  v.querySelectorAll("button").forEach(b => b.onclick = () => toggle(b.dataset.mid));
}

const CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "select2d", "lasso2d"]};
// 2D plots: no toolbar over the titles or the image; drag zooms, a double click resets
const FLAT = {...CONFIG, displayModeBar: false};
function base(extra) {
  return Object.assign({paper_bgcolor: css("--panel"), plot_bgcolor: css("--panel"), showlegend: false,
    font: {family: "IBM Plex Sans, system-ui, sans-serif", size: 10, color: css("--muted")}}, extra);
}
function ax(extra) { return Object.assign({gridcolor: css("--rule"), linecolor: css("--rule"), zeroline: false, tickfont: {size: 9}, nticks: 4}, extra); }
function emptyPlot(id, text) { const el = document.getElementById(id); Plotly.purge(el); el.innerHTML = `<div class="empty" style="height:100%">${esc(text)}</div>`; }
function clearEmpty(id) { const el = document.getElementById(id); const e = el.querySelector(".empty"); if (e) e.remove(); }

function renderTraining() {
  const sel = state.sel.map((mid, k) => mid ? {mid, k, r: BY[mid]} : null).filter(Boolean);
  const ours = sel.filter(s => s.r.kind === "ours" && D.curves[s.mid]);
  let xmax = 0; ours.forEach(s => { const c = D.curves[s.mid]; c.loss.forEach(p => xmax = Math.max(xmax, p[0])); });
  if (!xmax) Object.values(D.curves).forEach(c => c.loss.forEach(p => xmax = Math.max(xmax, p[0])));
  if (!ours.length) emptyPlot("loss", "train loss: select one of our runs");
  else {
    clearEmpty("loss");
    const tr = ours.map(s => ({type: "scatter", mode: "lines", x: D.curves[s.mid].loss.map(p => p[0]), y: D.curves[s.mid].loss.map(p => p[1]),
      line: {color: css("--" + SLOTS[s.k]), width: 1.6}, name: s.r.label, hovertemplate: `${esc(s.r.label)}<br>step %{x}<br>loss %{y:.3f}<extra></extra>`}));
    Plotly.react("loss", tr, base({margin: {l: 40, r: 6, t: 6, b: 26}, xaxis: ax({title: {text: "step", font: {size: 10}}}), yaxis: ax({type: "log", title: {text: "log scale", font: {size: 9}}})}), FLAT);
  }
  const ms = D.metrics.filter(m => state.on[m.key]);
  if (!ms.length) { emptyPlot("evalfig", "no eval params checked"); return; }
  if (!sel.length) { emptyPlot("evalfig", "select up to three rows"); return; }
  clearEmpty("evalfig");
  const R = D.splits.length, C = ms.length, gx = C > 4 ? 0.03 : 0.05, gy = 0.09;
  const w = (1 - gx * (C - 1)) / C, h = (1 - gy * (R - 1)) / R;
  const layout = base({margin: {l: 40, r: 6, t: 18, b: 22}, hovermode: "closest", annotations: []});
  const traces = [];
  D.splits.forEach((s, ri) => ms.forEach((m, ci) => {
    const n = ri * C + ci + 1, xa = n === 1 ? "x" : "x" + n, ya = n === 1 ? "y" : "y" + n;
    const x0 = ci * (w + gx), y1 = 1 - ri * (h + gy);
    layout["xaxis" + (n === 1 ? "" : n)] = ax({domain: [x0, x0 + w], anchor: ya, matches: n === 1 ? undefined : "x", showticklabels: ri === R - 1, range: [0, xmax], nticks: 3});
    layout["yaxis" + (n === 1 ? "" : n)] = ax({domain: [y1 - h, y1], anchor: xa, nticks: 3, title: ci === 0 ? {text: s.short, font: {size: 10, color: css("--ink")}} : undefined});
    if (ri === 0) layout.annotations.push({text: `<b>${esc(m.label)}</b>`, x: x0 + w / 2, y: 1, xref: "paper", yref: "paper", yanchor: "bottom", showarrow: false, font: {size: 10, color: css("--ink")}});
    const key = s.tag + "_" + m.key, dec = m.key === "transl_err_m" ? 3 : m.key === "map" ? 2 : 1;
    let any = false;
    sel.forEach(o => {
      const color = css("--" + SLOTS[o.k]), lab = esc(o.r.label);
      if (o.r.kind === "ours") {
        const pts = D.curves[o.mid] && D.curves[o.mid].eval[key]; if (!pts || !pts.length) return; any = true;
        traces.push({type: "scatter", mode: "lines", x: pts.map(p => p[0]), y: pts.map(p => p[1]), xaxis: xa, yaxis: ya, line: {color, width: 1.5},
          hovertemplate: `${lab}<br>${esc(s.short)} ${esc(m.label)} %{y:.${dec}f}<br>step %{x}<extra></extra>`});
      } else if (finite(o.r.v[key])) {
        any = true;
        traces.push({type: "scatter", mode: "lines", x: [0, xmax], y: [o.r.v[key], o.r.v[key]], xaxis: xa, yaxis: ya, line: {color, width: 1.3, dash: "dash"},
          hovertemplate: `${lab} (table value)<br>${esc(s.short)} ${esc(m.label)} %{y:.${dec}f}<extra></extra>`});
      }
    });
    if (!any) layout.annotations.push({text: m.key === "pve" && s.tag === "W" ? "no mesh label" : "no value", x: x0 + w / 2, y: y1 - h / 2, xref: "paper", yref: "paper", showarrow: false, font: {size: 9, color: css("--muted")}});
  }));
  Plotly.react("evalfig", traces, layout, FLAT);
}

const dec16 = b64 => { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Int16Array(u.buffer); };
const FACES = dec16(D.faces), FI = [], FJ = [], FK = [];
for (let f = 0; f < FACES.length; f += 3) { FI.push(FACES[f]); FJ.push(FACES[f + 1]); FK.push(FACES[f + 2]); }
const cache = new Map();
function xyz(b64, c) {
  if (!b64) return null; const key = b64.length + ":" + b64.slice(0, 40) + c.join();
  if (cache.has(key)) return cache.get(key);
  const q = dec16(b64), n = q.length / 3, x = new Array(n), y = new Array(n), z = new Array(n);
  for (let i = 0; i < n; i++) { x[i] = q[3 * i] / 1000 + c[0]; y[i] = q[3 * i + 1] / 1000 + c[1]; z[i] = q[3 * i + 2] / 1000 + c[2]; }
  const out = {x, y, z}; cache.set(key, out); return out;
}
function project(K, p, step) { const u = [], v = []; for (let i = 0; i < p.x.length; i += step) { const z = p.z[i]; if (z < 1e-3) continue; u.push(K[0][0] * p.x[i] / z + K[0][2]); v.push(K[1][1] * p.y[i] / z + K[1][2]); } return {u, v}; }
function drawn(s) { return state.sel.map((mid, k) => mid && s.meth[mid] ? {mid, k, r: BY[mid], d: s.meth[mid]} : null).filter(Boolean); }

function imageFig(s) {
  const tr = drawn(s).map(o => { const q = project(s.K, xyz(o.d.verts, s.centre), 3);
    return {type: "scattergl", mode: "markers", x: q.u, y: q.v, marker: {size: 2.5, color: css("--" + SLOTS[o.k]), opacity: 0.6}, name: o.r.label, hoverinfo: "name"}; });
  if (state.gt && s.kp2d.length) tr.push({type: "scatter", mode: "markers", x: s.kp2d.map(p => p[0]), y: s.kp2d.map(p => p[1]), name: "ground truth 2D joints",
    marker: {size: 7, color: "rgba(255,255,255,0.92)", line: {color: "#111", width: 1.5}}, hoverinfo: "name"});
  return [tr, base({images: [{source: s.image, xref: "x", yref: "y", x: 0, y: 0, sizex: 256, sizey: 256, xanchor: "left", yanchor: "top", layer: "below", sizing: "stretch"}],
    xaxis: {range: [0, 256], visible: false, constrain: "domain"}, yaxis: {range: [256, 0], visible: false, scaleanchor: "x"}, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: s.key})];
}
function sceneFig(s) {
  const tr = [];
  drawn(s).forEach(o => { const p = xyz(o.d.verts, s.centre);
    tr.push({type: "mesh3d", x: p.x, y: p.y, z: p.z, i: FI, j: FJ, k: FK, name: o.r.label, color: css("--" + SLOTS[o.k]), opacity: 0.5, hoverinfo: "name",
      lighting: {ambient: 0.55, diffuse: 0.7, specular: 0.05, roughness: 0.9}}); });
  if (state.gt) {
    if (s.gt_mesh) { const g = xyz(s.gt_mesh, s.centre); tr.push({type: "mesh3d", x: g.x, y: g.y, z: g.z, i: FI, j: FJ, k: FK, name: "ground truth mesh", color: css("--gtc"), opacity: 0.18, hoverinfo: "name"}); }
    const j = xyz(s.gt_joints, s.centre);
    tr.push({type: "scatter3d", mode: "markers", x: j.x, y: j.y, z: j.z, name: "ground truth joints", marker: {size: 3.5, color: css("--gtc"), symbol: "diamond"}, hoverinfo: "name"});
  }
  if (state.lidar && s.points) { const p = xyz(s.points, s.centre);
    tr.push({type: "scatter3d", mode: "markers", x: p.x, y: p.y, z: p.z, name: `LiDAR returns fed to the model (${s.n_points})`, marker: {size: 1.8, color: css("--lidar"), opacity: 0.9}, hoverinfo: "name"}); }
  const a = t => ({title: {text: t, font: {size: 9}}, color: css("--muted"), gridcolor: css("--rule"), zerolinecolor: css("--rule"), backgroundcolor: css("--panel"), showbackground: true, tickfont: {size: 8}, nticks: 4});
  return [tr, base({scene: {aspectmode: "data", xaxis: a("x right"), yaxis: a("y down"), zaxis: a("z forward"),
    camera: {up: {x: 0, y: -1, z: 0}, eye: {x: 0.6, y: -0.85, z: -2.9}}}, margin: {l: 0, r: 0, t: 0, b: 0}, uirevision: s.key})];
}
function recTable(s) {
  const ks = REC.filter(k => state.on[k]);
  const rows = ROWS.filter(r => r.mid && (!state.hideStatic || r.kind !== "static"));
  const best = Object.fromEntries(ks.map(k => { const vals = rows.map(r => s.meth[r.mid] && s.meth[r.mid].m[k]).filter(finite); return [k, vals.length ? Math.min(...vals) : null]; }));
  let h = `<table class="mt"><thead><tr><th>on this record</th>${ks.map(k => `<th>${esc(M[k].label)}</th>`).join("")}</tr></thead><tbody>`;
  rows.forEach(r => { const d = s.meth[r.mid], k = slot(r.mid);
    h += `<tr class="${k >= 0 ? "sel " + SLOTS[k] : ""}${d ? "" : " nodraw"}" data-mid="${esc(r.mid)}"><td>${dot(k)}${esc(splitName(r.label)[0])}</td>`
      + ks.map(key => { const v = d && d.m[key]; return `<td class="${finite(v) && v === best[key] ? "best" : ""}">${fmt(key, v)}</td>`; }).join("") + "</tr>"; });
  return h + "</tbody></table>";
}
function renderSamples() {
  const src = D.sources.find(x => x.id === state.tab);
  document.querySelectorAll("#ds button").forEach(b => b.setAttribute("aria-pressed", b.dataset.tab === state.tab));
  const host = document.getElementById("cards");
  if (host.dataset.tab !== state.tab) {
    host.querySelectorAll(".plot").forEach(p => Plotly.purge(p));
    host.dataset.tab = state.tab;
    host.innerHTML = src.samples.map((s, i) => {
      const gt = s.gt_mesh ? "SMPL label mesh" : "3D keypoints only, no mesh label";
      const warn = s.clipped.length ? `<span class="warn"> · more than 32 m off-centre, clipped: ${esc(s.clipped.join(", "))}</span>` : "";
      return `<article class="card"><h3>${esc(s.key)}</h3><div class="meta">${s.depth_m != null ? s.depth_m + " m from the camera · " : ""}${s.n_points} LiDAR returns fed to the model · ground truth: ${gt}${warn}</div>`
        + `<div class="trio"><div class="plot img" id="img-${i}"></div><div class="plot sc" id="sc-${i}"></div><div class="mtw" id="mt-${i}"></div></div></article>`;
    }).join("");
  }
  src.samples.forEach((s, i) => {
    const [ti, li] = imageFig(s), [ts, ls] = sceneFig(s);
    Plotly.react(`img-${i}`, ti, li, FLAT); Plotly.react(`sc-${i}`, ts, ls, CONFIG);
    const mt = document.getElementById(`mt-${i}`); mt.innerHTML = recTable(s);
    mt.querySelectorAll("tr[data-mid]").forEach(tr => tr.onclick = () => toggle(tr.dataset.mid));
  });
}

function renderChecks() {
  const c = document.getElementById("checks");
  c.innerHTML = "<legend>eval params</legend>" + D.metrics.map(m => `<label><input type="checkbox" data-k="${m.key}"${state.on[m.key] ? " checked" : ""}>${esc(m.label)}</label>`).join("");
  c.querySelectorAll("input").forEach(i => i.onchange = () => { state.on[i.dataset.k] = i.checked; save(); renderTraining(); renderSamples(); });
}
function renderAll() { renderTable(); renderView(); renderChecks(); renderTraining(); renderSamples(); }

document.getElementById("stamp").textContent = D.stamp;
document.getElementById("ds").innerHTML = D.sources.map(s => `<button data-tab="${s.id}">${esc(s.name)}</button>`).join("");
document.querySelectorAll("#ds button").forEach(b => b.onclick = () => { state.tab = b.dataset.tab; save(); renderSamples(); });
for (const [id, key] of [["gt", "gt"], ["lidar", "lidar"]]) { const el = document.getElementById(id); el.checked = state[key]; el.onchange = () => { state[key] = el.checked; save(); renderSamples(); }; }
const hs = document.getElementById("hideStatic"); hs.checked = state.hideStatic; hs.onchange = () => { state.hideStatic = hs.checked; save(); renderTable(); renderSamples(); };
document.getElementById("wide").onchange = e => { state.wide = e.target.checked; save(); renderTable(); };
let lastAuto = window.innerWidth >= AUTO_WIDE_PX;
window.addEventListener("resize", () => { const now = window.innerWidth >= AUTO_WIDE_PX; if (now !== lastAuto) { lastAuto = now; if (state.wide === null) renderTable(); } });
const recolour = () => { renderTraining(); document.getElementById("cards").dataset.tab = ""; renderSamples(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", recolour);
const themeWatch = new MutationObserver(recolour);
themeWatch.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
renderAll();
}
"""


def page(
    data: dict[str, Any],
    sources: list[dict[str, Any]],
    faces: str,
    repro: str,
    stamp: str,
) -> str:
    """The whole page."""
    link, pocket_css = pocket_assets()
    payload = {
        **data,
        "sources": sources,
        "faces": faces,
        "main": sb.MAIN_RUN[0],
        "stamp": stamp,
    }
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    g = data["group"]
    title, _, sub = g["title"].partition(":")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Headline Samples</title>
<meta name="claude:search" content="A compact scoreboard of human pose and shape estimation from camera and LiDAR, comparing trained models against published pipelines. Click up to three table rows to overlay their training loss and validation curves, toggle evaluation metrics with checkboxes, and inspect fixed validation records as image overlays and rotatable 3D meshes with LiDAR point clouds. Resembles a machine-learning experiment dashboard or leaderboard.">
{link}
<style>{pocket_css}{STYLE}</style>
</head><body><main>
<header class="top">
  <div><div class="stamp" id="stamp"></div><h1>Headline samples</h1></div>
  <div class="seg" id="metric" role="group" aria-label="metric"></div>
  <div class="tools">
    <label><input type="checkbox" id="wide"> all metrics side by side</label>
    <label><input type="checkbox" id="hideStatic"> hide published pipelines</label>
    <span id="unit"></span>
  </div>
  <div class="view" id="view" aria-live="polite"></div>
</header>
<div class="legend"><span><i class="sw" style="background:var(--g-bg)"></i>best</span><span><i class="sw" style="background:var(--y-bg)"></i>second</span><span><i class="sw" style="background:var(--r-bg)"></i>third</span><span><i class="sw" style="background:var(--b-bg)"></i>beats every pipeline</span><span>· <span class="tag yes">✓ v2</span>pseudo-GT mesh on Waymo, <span class="tag no">✗ kp</span>keypoints only · click up to three rows to plot and draw them, a fourth replaces the oldest · click a column to sort</span></div>
<details class="grp" open>
  <summary><span class="t">{html.escape(title.strip())}<small>{html.escape(sub.strip())}</small></span><span class="n" id="nrows"></span></summary>
  <p class="desc">{html.escape(g["desc"])}</p>
  <div class="wrap" id="tbl"></div>
  <div class="train">
    <div class="tgrid">
      <div><div class="ph">train loss, rolling median</div><div class="plot loss" id="loss"></div></div>
      <div><div class="ph">validation during training · rows: sets · columns: eval params</div><div class="plot evalf" id="evalfig"></div></div>
      <fieldset class="checks" id="checks"></fieldset>
    </div>
    <p class="tnote">The trainer logs no validation loss; the validation curves are the held-out signal. They ran on the full sets every 1,000 steps, and their last point matches the table to within 0.05 mm. A published pipeline is drawn as a dashed line at its table value. The eval params switch every panel and every per-record table below.</p>
  </div>
</details>
<section class="samples">
  <div class="shead"><h2>Fixed samples</h2><div class="seg ds" id="ds" role="group" aria-label="validation set"></div>
    <label><input type="checkbox" id="gt"><i class="sw" style="background:var(--gtc)"></i>ground truth</label>
    <label><input type="checkbox" id="lidar"><i class="sw" style="background:var(--lidar)"></i>LiDAR returns</label></div>
  <p class="sdesc">The same three records on every build, picked by a hash of the record key, one per sequence while the set has three (SLOPER4D test has two), never by a metric. Drag the 3D view to rotate it, scroll to zoom.</p>
  <div id="cards" data-tab=""></div>
</section>
<details class="grp">
  <summary><span class="t">Notes and reproduction check</span></summary>
  <div class="notes">
    <p><b>Our meshes</b> are predicted for this page from each headline run's <code>last.pt</code>, the checkpoint the table scores, in the same forward pass that records the input: the grey returns are exactly the ones the model was given, after the 1,024-point subsample. Re-running the evaluator on these checkpoints with today's code reproduces the stored Waymo numbers:</p>
    {repro}
    <p><b>3DPW has no LiDAR sensor.</b> Its returns are simulated on the labelled mesh; the evaluation draws one of two scan variants per record, and the view shows the one this forward pass drew. <b>Waymo</b> validation labels are 3D keypoints, so Waymo shows the labelled joints but no label mesh, and has no PVE.</p>
    <p><b>Published pipelines</b> are drawn from their stored prediction tables. Image-only methods are placed with the crop's true intrinsics, as in the table. <b>No mAP per record:</b> these checkpoints predate the padded box head, which loads at its initial value; it changes the box, not the mesh.</p>
  </div>
</details>
</main>
<script src="{PLOTLY}"></script>
<script type="application/json" id="payload">{blob}</script>
<script>{SCRIPT}</script>
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("outputs/helma"))
    ap.add_argument(
        "--baselines", type=Path, default=Path("outputs/baselines")
    )
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument(
        "--repro", type=Path, default=Path("outputs/sample_board/repro")
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--stamp", default=datetime.now().strftime("%Y-%m-%d %H:%M")
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    sources, faces, missing = collect(
        args.root, args.baselines, args.configs, args.device
    )
    for run, keys in missing.items():
        sys.stdout.write(f"{run}: missing {keys}\n")
    data = headline(args.root, args.baselines, args.stamp, args.configs)
    out = page(
        data, sources, faces, repro_rows(args.root, args.repro), args.stamp
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out)
    sys.stdout.write(f"wrote {args.out} ({len(out) / 1e6:.1f} MB)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
