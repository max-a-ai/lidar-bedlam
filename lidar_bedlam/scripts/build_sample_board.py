"""Headline table plus fixed validation samples, in the image and in 3D.

An alternative scoreboard for checking by eye that the predictions are
realistic. The headline table is the live board's, rendered by the same
loaders (``build_scoreboard``). Under it, three records per validation set,
the same records on every build: they are ordered by a hash of the record
key and taken one per sequence while the split has enough, so no metric of
any method ever influences the choice and failures are shown as often as
successes.

Each record gets the crop with the meshes projected through the crop
intrinsics, and a rotatable 3D view in the camera frame of the LiDAR returns
with the meshes and the label. One of our headline runs and one published
pipeline are drawn at a time (two hues; eight overlaid meshes cannot be told
apart), every method's errors are in the table under the views.

Our meshes are predicted here from each headline run's ``last.pt`` - the
checkpoint the table scores - in the same forward pass that records the
input, so every mesh is drawn against exactly the returns it was predicted
from. The published pipelines' meshes come from their stored prediction
tables. Per-record errors use the paper protocol (``sample_metrics``).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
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
    """``n`` records by key hash, one per sequence while there are enough; no metric is consulted.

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


def _m(m: SampleMetrics) -> dict[str, float | None]:
    def f(v: float) -> float | None:
        return round(float(v), 4) if np.isfinite(v) else None

    return {
        "mpjpe": f(m.mpjpe),
        "pa": f(m.pa_mpjpe),
        "transl": f(m.transl_err_m),
    }


@torch.no_grad()
def collect(
    root: Path,
    baselines: Path,
    configs: Path,
    device: str,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Every sample's payload, and per run the checkpoint keys it lacked."""
    runs = headline_runs()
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
            valid = rec["joints3d_valid"]
            gt_joints = rec["joints3d"][valid]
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
                    "ours": {},
                    "pipelines": {},
                    "clipped": [],
                }
            )

    missing: dict[str, list[str]] = {}
    for _label, run in runs:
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
                s["ours"][run] = {"verts": enc, "m": _m(ms[b])}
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
                s["pipelines"][label] = {"verts": enc, "m": _m(ms[j])}
                if clipped:
                    s["clipped"].append(label)

    faces = np.asarray(smpl.faces, dtype="<i2")
    payload: dict[str, Any] = {
        "faces": base64.b64encode(faces.tobytes()).decode(),
        "runs": [{"label": lb, "run": r} for lb, r in runs],
        "main": sb.MAIN_RUN[0],
        "pipelines": [lb for _, lb, _ in sb.STATIC_ROWS],
        "sources": [
            {"id": s, "name": SOURCES[s][0], "samples": samples[s]}
            for s in SOURCES
        ],
    }
    return payload, missing


def headline_table(root: Path, baselines: Path) -> str:
    """The live board's headline group, rendered by its own code."""
    g = sb.GROUPS[0]
    reported = [
        sb.Row(label, note, "static", dict.fromkeys(sb._keys()) | dict(vals))
        for label, note, vals in sb.REPORTED_ROWS
    ]
    rows = (
        sb.static_rows(baselines / "results_static.json", sb.STATIC_ROWS)
        + reported
        + sb.group_rows(root, g.rows, g.pending)
    )
    return (
        f"<h2>{g.title}</h2><p class='desc'>{g.desc}</p>{sb.table_html(rows)}"
    )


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
            f"<tr><td>{html.escape(label)}</td><td class='num'>{a:.2f}</td>"
            f"<td class='num'>{b:.2f}</td><td class='num'>{abs(a - b):.3f}</td></tr>"
        )
    if not out:
        return ""
    return (
        "<div class='mtwrap'><table class='repro'><thead><tr><th>run</th><th>stored eval</th>"
        "<th>re-run here</th><th>&#916; mm</th></tr></thead><tbody>"
        + "".join(out)
        + "</tbody></table></div>"
    )


STYLE_EXTRA = """
:root{--series-ours:#e34948;--series-cmp:#2a78d6;--gt-ink:#1A2421;--lidar:#8A938F}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--series-ours:#e66767;--series-cmp:#3987e5;--gt-ink:#E7ECE9;--lidar:#7E8A85}}
:root[data-theme="dark"]{--series-ours:#e66767;--series-cmp:#3987e5;--gt-ink:#E7ECE9;--lidar:#7E8A85}
main,.panel,.card{grid-template-columns:minmax(0,1fr)}
.controls{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;font-size:.88rem;color:var(--muted)}
.controls label{display:inline-flex;gap:8px;align-items:center}
.controls select{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:4px 8px;max-width:100%}
.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px}
.tabs{display:flex;flex-wrap:wrap;gap:6px;border-bottom:1px solid var(--rule)}
.tabs button{font:inherit;font-weight:600;color:var(--muted);background:none;border:0;border-bottom:2px solid transparent;padding:8px 12px;cursor:pointer}
.tabs button[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent)}
.panel{display:grid;gap:28px}.panel[hidden]{display:none}
.card{border:1px solid var(--rule);border-radius:8px;background:var(--panel);padding:16px;display:grid;gap:12px;min-width:0}
.card h3{margin:0;font-size:.95rem;font-weight:600;font-family:"IBM Plex Mono",monospace;overflow-wrap:anywhere}
.card .meta{font-size:.82rem;color:var(--muted)}
.views{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.35fr);gap:12px}
.plot{min-height:360px;min-width:0}
.mt{width:auto;min-width:0;border-collapse:collapse;font-size:.84rem}
.mt td,.mt th{padding:4px 8px;text-align:right;white-space:nowrap}
.mt td:first-child,.mt th:first-child{text-align:left;white-space:normal}
.mt tr.sel-ours td:first-child{box-shadow:inset 3px 0 0 var(--series-ours)}
.mt tr.sel-cmp td:first-child{box-shadow:inset 3px 0 0 var(--series-cmp)}
.mtwrap{overflow-x:auto}
table.repro{min-width:0;width:auto}table.repro td:first-child{white-space:normal}
.mt th{white-space:normal;vertical-align:bottom}
.warn{color:var(--r-ink)}
@media (max-width:760px){.views{grid-template-columns:1fr}.plot{min-height:320px}}
"""

SCRIPT = r"""
const DATA = JSON.parse(document.getElementById("payload").textContent);
const dec = (b64) => { const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Int16Array(u.buffer); };
const FACES = dec(DATA.faces);
const FI = [], FJ = [], FK = [];
for (let f = 0; f < FACES.length; f += 3) { FI.push(FACES[f]); FJ.push(FACES[f+1]); FK.push(FACES[f+2]); }
const cache = new Map();
function xyz(b64, c) {
  if (!b64) return null;
  const key = b64.length + ":" + b64.slice(0, 32) + c.join();
  if (cache.has(key)) return cache.get(key);
  const q = dec(b64), n = q.length / 3, x = new Array(n), y = new Array(n), z = new Array(n);
  for (let i = 0; i < n; i++) { x[i] = q[3*i]/1000 + c[0]; y[i] = q[3*i+1]/1000 + c[1]; z[i] = q[3*i+2]/1000 + c[2]; }
  const out = {x, y, z}; cache.set(key, out); return out;
}
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const state = { ours: DATA.main, cmp: "none", gt: true, lidar: true, tab: DATA.sources[0].id };

function project(K, p, step) {
  const u = [], v = [];
  for (let i = 0; i < p.x.length; i += step) {
    const z = p.z[i]; if (z < 1e-3) continue;
    u.push(K[0][0]*p.x[i]/z + K[0][2]); v.push(K[1][1]*p.y[i]/z + K[1][2]);
  }
  return {u, v};
}
function oursLabel() { return DATA.runs.find(r => r.run === state.ours).label; }

function imageFig(s) {
  const C = { ours: css("--series-ours"), cmp: css("--series-cmp"), gt: css("--gt-ink") };
  const tr = [];
  const add = (p, name, color) => { if (!p) return; const q = project(s.K, p, 3);
    tr.push({type: "scattergl", mode: "markers", x: q.u, y: q.v, name,
      marker: {size: 2.5, color, opacity: 0.55}, hoverinfo: "name"}); };
  const o = s.ours[state.ours];
  if (o) add(xyz(o.verts, s.centre), oursLabel(), C.ours);
  const c = state.cmp !== "none" ? s.pipelines[state.cmp] : null;
  if (c) add(xyz(c.verts, s.centre), state.cmp, C.cmp);
  if (state.gt && s.kp2d.length) tr.push({type: "scatter", mode: "markers",
    x: s.kp2d.map(p => p[0]), y: s.kp2d.map(p => p[1]), name: "GT 2D joints",
    marker: {size: 8, color: "rgba(255,255,255,0.92)", line: {color: "#111", width: 1.5}}, hoverinfo: "name"});
  const layout = { images: [{source: s.image, xref: "x", yref: "y", x: 0, y: 0,
      sizex: 256, sizey: 256, xanchor: "left", yanchor: "top", layer: "below", sizing: "stretch"}],
    xaxis: {range: [0, 256], visible: false, constrain: "domain"},
    yaxis: {range: [256, 0], visible: false, scaleanchor: "x"},
    margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: true,
    legend: {orientation: "h", y: -0.02, yanchor: "top", itemsizing: "constant", font: {color: css("--muted"), size: 11}},
    paper_bgcolor: css("--panel"), plot_bgcolor: css("--panel"), uirevision: s.key };
  return {tr, layout};
}

function sceneFig(s) {
  const C = { ours: css("--series-ours"), cmp: css("--series-cmp"), gt: css("--gt-ink"),
              lidar: css("--lidar"), ink: css("--ink"), muted: css("--muted"), rule: css("--rule") };
  const tr = [];
  const mesh = (p, name, color, opacity) => { if (!p) return;
    tr.push({type: "mesh3d", x: p.x, y: p.y, z: p.z, i: FI, j: FJ, k: FK, name, color, opacity,
      showlegend: true, hoverinfo: "name", flatshading: false,
      lighting: {ambient: 0.55, diffuse: 0.7, specular: 0.05, roughness: 0.9}}); };
  const o = s.ours[state.ours];
  if (o) mesh(xyz(o.verts, s.centre), oursLabel(), C.ours, 0.6);
  const c = state.cmp !== "none" ? s.pipelines[state.cmp] : null;
  if (c) mesh(xyz(c.verts, s.centre), state.cmp, C.cmp, 0.45);
  if (state.gt) {
    if (s.gt_mesh) mesh(xyz(s.gt_mesh, s.centre), "GT mesh", C.gt, 0.22);
    const j = xyz(s.gt_joints, s.centre);
    tr.push({type: "scatter3d", mode: "markers", x: j.x, y: j.y, z: j.z, name: "GT joints",
      marker: {size: 4, color: C.gt, symbol: "diamond"}, hoverinfo: "name"});
  }
  if (state.lidar && s.points) { const p = xyz(s.points, s.centre);
    tr.push({type: "scatter3d", mode: "markers", x: p.x, y: p.y, z: p.z,
      name: "LiDAR returns fed to ours (" + s.n_points + ")",
      marker: {size: 2, color: C.lidar, opacity: 0.9}, hoverinfo: "name"}); }
  const ax = (t) => ({title: {text: t, font: {color: C.muted, size: 11}}, color: C.muted,
    gridcolor: C.rule, zerolinecolor: C.rule, backgroundcolor: css("--panel"), showbackground: true});
  const layout = { scene: { aspectmode: "data",
      xaxis: ax("x [m] right"), yaxis: ax("y [m] down"), zaxis: ax("z [m] forward"),
      camera: {up: {x: 0, y: -1, z: 0}, eye: {x: 0.6, y: -0.85, z: -2.9}} },
    margin: {l: 0, r: 0, t: 0, b: 0}, showlegend: true,
    legend: {orientation: "h", y: -0.02, yanchor: "top", itemsizing: "constant", font: {color: C.muted, size: 11}},
    paper_bgcolor: css("--panel"), uirevision: s.key };
  return {tr, layout};
}

const fmt = (v, d) => v === null || v === undefined ? "–" : v.toFixed(d);
function table(s) {
  const row = (label, m, cls) => `<tr class="${cls}"><td>${label}</td><td>${fmt(m && m.mpjpe, 1)}</td>` +
    `<td>${fmt(m && m.pa, 1)}</td><td>${fmt(m && m.transl, 3)}</td></tr>`;
  let h = "<table class='mt'><thead><tr><th>method</th><th>MPJPE mm</th><th>PA-MPJPE mm</th>" +
    "<th>placement m</th></tr></thead><tbody>";
  for (const r of DATA.runs) h += row(r.label, s.ours[r.run] && s.ours[r.run].m,
    r.run === state.ours ? "sel-ours" : "");
  for (const p of DATA.pipelines) h += row(p, s.pipelines[p] ? s.pipelines[p].m : null,
    p === state.cmp ? "sel-cmp" : "");
  return h + "</tbody></table>";
}

const CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage"]};
function render(source) {
  const src = DATA.sources.find(x => x.id === source);
  src.samples.forEach((s, i) => {
    const im = imageFig(s), sc = sceneFig(s);
    Plotly.react(`img-${source}-${i}`, im.tr, im.layout, CONFIG);
    Plotly.react(`sc-${source}-${i}`, sc.tr, sc.layout, CONFIG);
    document.getElementById(`mt-${source}-${i}`).innerHTML = table(s);
  });
}
function purge(source) {
  const src = DATA.sources.find(x => x.id === source);
  src.samples.forEach((_, i) => { Plotly.purge(`img-${source}-${i}`); Plotly.purge(`sc-${source}-${i}`); });
}
function show(tab) {
  if (state.tab !== tab) purge(state.tab);
  state.tab = tab;
  document.querySelectorAll(".tabs button").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach(p => p.hidden = p.dataset.tab !== tab);
  render(tab);
}
document.getElementById("ours").addEventListener("change", e => { state.ours = e.target.value; render(state.tab); });
document.getElementById("cmp").addEventListener("change", e => { state.cmp = e.target.value; render(state.tab); });
document.getElementById("gt").addEventListener("change", e => { state.gt = e.target.checked; render(state.tab); });
document.getElementById("lidar").addEventListener("change", e => { state.lidar = e.target.checked; render(state.tab); });
document.querySelectorAll(".tabs button").forEach(b => b.addEventListener("click", () => show(b.dataset.tab)));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render(state.tab));
show(state.tab);
"""


def page(payload: dict[str, Any], table: str, repro: str, stamp: str) -> str:
    """The whole page."""
    runs = payload["runs"]
    ours_opts = "".join(
        f"<option value='{r['run']}'{' selected' if r['run'] == payload['main'] else ''}>"
        f"{html.escape(r['label'])}</option>"
        for r in runs
    )
    cmp_opts = "<option value='none'>none</option>" + "".join(
        f"<option>{html.escape(p)}</option>" for p in payload["pipelines"]
    )
    tabs, panels = [], []
    for src in payload["sources"]:
        sid = src["id"]
        tabs.append(
            f"<button role='tab' data-tab='{sid}' aria-selected='false'>"
            f"{html.escape(src['name'])}</button>"
        )
        cards = []
        for i, s in enumerate(src["samples"]):
            gt = (
                "SMPL label mesh"
                if s["gt_mesh"]
                else "3D keypoints only (no mesh label)"
            )
            warn = (
                f"<span class='warn'> · more than {INT16_MM:.0f} m off-centre, "
                f"clipped in the view: {html.escape(', '.join(s['clipped']))}</span>"
                if s["clipped"]
                else ""
            )
            cards.append(
                f"<article class='card'><h3>{html.escape(s['key'])}</h3>"
                f"<div class='meta'>{s.get('depth_m', '–')} m from the camera · "
                f"{s['n_points']} LiDAR returns fed to the model · GT: {gt}{warn}</div>"
                f"<div class='views'><div class='plot' id='img-{sid}-{i}'></div>"
                f"<div class='plot' id='sc-{sid}-{i}'></div></div>"
                f"<div class='mtwrap' id='mt-{sid}-{i}'></div></article>"
            )
        panels.append(
            f"<div class='panel' role='tabpanel' data-tab='{sid}' hidden>"
            + "".join(cards)
            + "</div>"
        )
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Headline Samples</title>
{sb.FONTS}
<style>{sb.STYLE}{STYLE_EXTRA}</style>
<script src="{PLOTLY}"></script>
</head><body><main>
<header>
  <div class="eyebrow">{html.escape(stamp)}</div>
  <h1>Headline samples: the meshes behind the numbers</h1>
  <p class="lede">The headline table of the live board, then three validation records per set drawn as the models predicted them: the crop with the meshes projected through its intrinsics, and a rotatable 3D view of the LiDAR returns, the meshes and the label in the camera frame (drag to rotate, scroll to zoom). The records are the same on every build and were chosen by a hash of the record key, one per sequence where the split has three (SLOPER4D test has only two) &mdash; no metric of any method was consulted, so a failure is as likely to appear as a success.</p>
</header>
<section>{table}</section>
<section>
<h2>Fixed samples</h2>
<p class="desc">One of our headline runs and one published pipeline at a time: eight overlaid meshes cannot be told apart, so colour encodes the role, not the method. Every method's errors on the record are in the table under the views (paper protocol: root-relative MPJPE and PA-MPJPE in mm, placement in metres).</p>
<div class="controls">
  <label><span class="swatch" style="background:var(--series-ours)"></span>ours <select id="ours">{ours_opts}</select></label>
  <label><span class="swatch" style="background:var(--series-cmp)"></span>compare with <select id="cmp">{cmp_opts}</select></label>
  <label><input type="checkbox" id="gt" checked> ground truth</label>
  <label><input type="checkbox" id="lidar" checked> LiDAR returns</label>
</div>
</section>
<section>
<div class="tabs" role="tablist">{"".join(tabs)}</div>
{"".join(panels)}
</section>
<section class="notes">
<p><b>Our meshes</b> are predicted for this page from each headline run's <code>last.pt</code>, the checkpoint the table scores, in the same forward pass that records the input: the grey returns are exactly the ones the model was given (after the 1,024-point subsample), not a re-read of the shard. Re-running the evaluator on these checkpoints with today's code reproduces the stored Waymo numbers:</p>
{repro}
<p><b>3DPW has no LiDAR sensor.</b> Its returns are simulated on the labelled mesh; the evaluation draws one of the two <code>main</code> scan variants per record, and the view shows the one this forward pass drew. <b>Waymo</b> validation labels are 3D keypoints, so Waymo shows the labelled joints but no label mesh.</p>
<p><b>Published pipelines</b> are drawn from their stored prediction tables (<code>outputs/baselines/&lt;method&gt;/&lt;set&gt;.npz</code>); a dash means the pipeline produced no prediction for the record. Their placement for image-only methods comes from the crop's true intrinsics, as in the table.</p>
<p><b>Not shown per record: box IoU.</b> These checkpoints predate the padded box head, which loads at its initial value; it changes the box, not the mesh, so the per-record table keeps to the mesh-derived errors.</p>
</section>
</main>
<script type="application/json" id="payload">{data}</script>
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
    payload, missing = collect(
        args.root, args.baselines, args.configs, args.device
    )
    for run, keys in missing.items():
        sys.stdout.write(f"{run}: missing {keys}\n")
    out = page(
        payload,
        headline_table(args.root, args.baselines),
        repro_rows(args.root, args.repro),
        args.stamp,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out)
    sys.stdout.write(f"wrote {args.out} ({len(out) / 1e6:.1f} MB)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
