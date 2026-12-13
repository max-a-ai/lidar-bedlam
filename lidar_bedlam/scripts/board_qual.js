// LiDAR-BEDLAM sample renderer for the scoreboard skill's template (window.BOARD_QUAL).
// Five fixed records per row: the crop with each mesh projected through its intrinsics,
// a rotatable 3D view (LiDAR returns, meshes, label, camera cone) and the per-record errors.
// The cards share one grid (subgrid rows), so title, info, image, 3D view and table line up
// across cards; a drawn scroll bar sits between the images and the 3D views.
(() => {
const P = JSON.parse(document.getElementById("payload").textContent);
const M = Object.fromEntries(P.metrics.map(m => [m.key, m])), REC = ["mpjpe", "pa_mpjpe", "pve", "abs_mpjpe", "transl_err_m"];
const esc = t => String(t).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const finite = v => v != null && Number.isFinite(v);
const fmt = (k, v) => finite(v) ? v.toFixed(M[k] && M[k].digits != null ? M[k].digits : 1) : "–";
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const PLOT_H = 230;  // image and 3D view: the same height on every card
const CONFIG = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "select2d", "lasso2d"]}, FLAT = {...CONFIG, displayModeBar: false};
const base = extra => Object.assign({paper_bgcolor: css("--panel"), plot_bgcolor: css("--panel"), font: {family: "IBM Plex Mono, monospace", size: 10, color: css("--ink")}, showlegend: false, height: PLOT_H, uirevision: "keep"}, extra);
const state = {gt: true, lidar: true, cone: true, on: {}};
// the scene is drawn in Plotly's own frame (z up): plot x = camera forward, plot y = camera
// left (-x), plot z = camera up (-y). Seen from the side, the rays run left to right.
const HOME = {up: {x: 0, y: 0, z: 1}, center: {x: 0, y: 0, z: 0}, eye: {x: 0, y: -2.0, z: 0.45}};
const HALF = 1.5; // the 3D box: 3 x 3 x 3 m around the label's pelvis
// touch screens: no Plotly toolbar (switching its tools lost the view); one finger rotates, buttons zoom
const TOUCH = matchMedia("(pointer: coarse)").matches;
const SCENE_CONFIG = TOUCH ? {responsive: true, displayModeBar: false, scrollZoom: false} : null;
function zoomScene(el, f) {
  const cam = (el._fullLayout && el._fullLayout.scene && el._fullLayout.scene.camera) || HOME, e = cam.eye, c = cam.center || {x: 0, y: 0, z: 0};
  Plotly.relayout(el, {"scene.camera": {up: cam.up, center: c, eye: {x: c.x + (e.x - c.x) * f, y: c.y + (e.y - c.y) * f, z: c.z + (e.z - c.z) * f}}});
}
function sceneButtons(el) {
  const box = document.createElement("div"); box.className = "zbtn";
  box.innerHTML = '<button type="button" data-f="0.8" aria-label="zoom in">+</button><button type="button" data-f="1.25" aria-label="zoom out">−</button><button type="button" data-f="0" aria-label="reset view">⟲</button>';
  box.querySelectorAll("button").forEach(b => { b.onclick = e => { e.stopPropagation(); const f = +b.dataset.f; f ? zoomScene(el, f) : Plotly.relayout(el, {"scene.camera": HOME}); }; });
  el.appendChild(box);
}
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
  // pelvis at (0, 0, 0); everything further than HALF from it is clipped, so the camera
  // and its rays enter the box from the left
  const P = [0, 1, 2].map(i => s.centre[i] + ((s.pelvis || [0, 0, 0])[i] || 0));
  const shift = (v, o) => v && v.map(q => q == null ? q : q - o);
  const neg = v => v && v.map(q => q == null ? q : -q);
  tr.forEach(t => { const x = shift(t.x, P[0]), y = shift(t.y, P[1]), z = shift(t.z, P[2]); t.x = z; t.y = neg(x); t.z = neg(y); });
  const a = t => ({title: {text: t, font: {size: 9}}, range: [-HALF, HALF], autorange: false, color: css("--muted"), gridcolor: css("--rule"), zerolinecolor: css("--rule"), backgroundcolor: css("--panel"), showbackground: true, tickfont: {size: 8}, nticks: 4});
  return [tr, base({scene: {aspectmode: "cube", xaxis: a("forward (m)"), yaxis: a("left (m)"), zaxis: a("up (m)"), camera: HOME, dragmode: "turntable", uirevision: "keep"}, margin: {l: 0, r: 0, t: 0, b: 0}})];
}
function recTable(list) {
  const ks = REC.filter(k => state.on[k] !== false), named = list.length > 1;
  const best = Object.fromEntries(ks.map(k => { const v = list.map(m => m.o && m.o.m[k]).filter(finite); return [k, v.length > 1 ? Math.min(...v) : null]; }));
  return `<table class="mt"><thead><tr>${named ? "<th></th>" : ""}${ks.map(k => `<th>${esc(M[k].label)}</th>`).join("")}</tr></thead><tbody>`
    + list.map(m => `<tr class="${m.cls || ""}">${named ? `<td><i class="dot"></i></td>` : ""}${ks.map(k => { const v = m.o && m.o.m[k]; return `<td class="${finite(v) && v === best[k] ? "best" : ""}">${fmt(k, v)}</td>`; }).join("")}</tr>`).join("")
    + "</tbody></table>";
}
// five records with every given row's mesh; each row = {r, name, color, cls}


// the scroll bar between images and 3D views: drawn, not native (phones hide native bars)
function midBar(wrap, cards) {
  const bar = document.createElement("div"), thumb = document.createElement("div");
  bar.className = "qbar"; thumb.className = "qthumb"; bar.appendChild(thumb); wrap.appendChild(bar);
  bar.setAttribute("role", "scrollbar"); bar.setAttribute("aria-label", "scroll the samples sideways"); bar.tabIndex = 0;
  const sync = () => {
    const room = bar.clientWidth - thumb.offsetWidth, span = cards.scrollWidth - cards.clientWidth;
    thumb.style.transform = `translateX(${span > 0 ? room * cards.scrollLeft / span : 0}px)`;
    bar.setAttribute("aria-valuenow", Math.round(100 * cards.scrollLeft / Math.max(span, 1)));
  };
  const layout = () => {
    const gap = cards.querySelector(".qgap"); if (!gap) return;
    bar.style.top = (gap.offsetTop + gap.offsetHeight / 2 - 9) + "px";
    const ratio = cards.clientWidth / Math.max(cards.scrollWidth, 1);
    bar.hidden = ratio >= 0.999;
    thumb.style.width = Math.max(28, ratio * bar.clientWidth) + "px";
    sync();
  };
  cards.addEventListener("scroll", sync, {passive: true});
  let drag = null;
  const free = on => { cards.style.scrollSnapType = on ? "none" : ""; };
  thumb.addEventListener("pointerdown", e => { e.stopPropagation(); e.preventDefault(); free(true); drag = {x: e.clientX, left: cards.scrollLeft}; thumb.setPointerCapture(e.pointerId); });
  thumb.addEventListener("pointermove", e => {
    if (!drag) return;
    const room = bar.clientWidth - thumb.offsetWidth, span = cards.scrollWidth - cards.clientWidth;
    cards.scrollLeft = drag.left + (e.clientX - drag.x) * span / Math.max(room, 1);
  });
  thumb.addEventListener("pointerup", () => { drag = null; free(false); });
  thumb.addEventListener("pointercancel", () => { drag = null; free(false); });
  bar.addEventListener("pointerdown", e => { if (e.target !== bar) return; const r = bar.getBoundingClientRect(); cards.scrollTo({left: (e.clientX - r.left) / r.width * cards.scrollWidth - cards.clientWidth / 2, behavior: "smooth"}); });
  bar.addEventListener("keydown", e => {
    const step = cards.clientWidth * 0.8;
    if (e.key === "ArrowRight") { cards.scrollLeft += step; e.preventDefault(); }
    if (e.key === "ArrowLeft") { cards.scrollLeft -= step; e.preventDefault(); }
  });
  bar.addEventListener("click", e => e.stopPropagation());
  if (window.ResizeObserver) new ResizeObserver(layout).observe(cards);
  requestAnimationFrame(layout);
}

window.BOARD_QUAL = {draw(host, ser, sh, ov) {
  Object.assign(state, ov);
  const live = ser.map(s => ({name: s.name, color: s.color, q: s.data && s.data.q})).filter(s => s.q);
  if (!live.length || !sh) {
    const note = (ser.find(s => s.data && s.data.note) || {data: {note: "no meshes for this row yet"}}).data.note;
    host.innerHTML = '<div class="empty">' + esc(note) + "</div>"; return;
  }
  faces(sh.faces);
  const all = sh.sources.flatMap(src => src.samples.map((s, i) => ({s, set: src.name, list: live.map(m => ({name: m.name, color: m.color, o: (m.q[src.id] || [])[i]}))})));
  host.innerHTML = '<div class="qwrap"><div class="cards">' + all.map(({s, set, list}) => {
    const o = list[0].o, gt = s.gt_mesh ? "SMPL label mesh" : "3D keypoints only";
    const miss = list.filter(m => !m.o).map(m => m.name), clip = list.filter(m => m.o && m.o.clipped).map(m => m.name);
    return '<article class="card"><h3><b>' + esc(set) + "</b> " + esc(s.key) + '</h3><div class="meta">' + (o && o.depth_m != null ? o.depth_m + " m away · " : "") + s.n_points + " returns · " + gt
      + (miss.length ? ' · <span class="warn">no prediction: ' + esc(miss.join(", ")) + "</span>" : "")
      + (clip.length ? ' · <span class="warn">clipped: ' + esc(clip.join(", ")) + "</span>" : "") + "</div>"
      + '<div class="plot img"></div><div class="qgap"></div><div class="plot sc"></div>' + recTable(list) + "</article>";
  }).join("") + "</div></div>";
  const cards = host.querySelector(".cards"), els = cards.querySelectorAll(".card");
  all.forEach(({s, list}, i) => {
    const [ti, li] = imageFig(s, list), [ts, ls] = sceneFig(s, list);
    const sc = els[i].querySelector(".sc"); Plotly.react(els[i].querySelector(".img"), ti, li, TOUCH ? {...FLAT, staticPlot: true} : FLAT); Plotly.react(sc, ts, ls, SCENE_CONFIG || CONFIG); sceneButtons(sc);
  });
  midBar(host.querySelector(".qwrap"), cards);
}};

const st = document.createElement("style");
st.textContent = `
.qwrap{position:relative}
.cards{display:grid;grid-auto-flow:column;grid-auto-columns:minmax(220px,1fr);grid-template-rows:auto auto ${PLOT_H}px 20px ${PLOT_H}px auto;column-gap:8px;overflow-x:auto;scroll-snap-type:x mandatory;overscroll-behavior-x:contain;scrollbar-width:none}
.cards::-webkit-scrollbar{display:none}
.card{grid-row:1 / span 6;display:grid;grid-template-rows:subgrid;row-gap:0;background:var(--panel);border:1px solid var(--rule);padding:6px;min-width:0;scroll-snap-align:start}
.card h3{margin:0 0 2px;font-size:11px;font-weight:400;overflow-wrap:anywhere}
.card .meta{font-size:11px;color:var(--muted);margin-bottom:4px}.card .warn{color:var(--down)}
.card .plot{border:0;min-height:0;overflow:hidden;position:relative}
.zbtn{position:absolute;top:4px;right:4px;display:flex;gap:4px;z-index:3}
.zbtn button{width:32px;height:32px;border:1px solid var(--rule);background:var(--ground);color:var(--ink);font:inherit;font-size:16px;cursor:pointer;padding:0}.card table{margin-top:4px}td.best{font-weight:600}
.qbar{position:absolute;left:0;right:0;height:18px;background:var(--chip);border:1px solid var(--rule);cursor:pointer;touch-action:none;z-index:2}
.qthumb{position:absolute;top:1px;left:0;height:14px;background:var(--muted);cursor:grab;touch-action:none}
.qbar:focus-visible{outline:2px solid var(--accent);outline-offset:1px}`;
document.head.appendChild(st);
})();
