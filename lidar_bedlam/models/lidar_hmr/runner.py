"""Batched, latency-bound inference of the LiDAR-HMR port.

The deployment contract: a frame arrives with the LiDAR returns inside
every pedestrian box, and all boxes must be fitted within a fixed time
budget on the car (RTX 4090) and the bicycle (Jetson Orin). The runner
turns a list of per-person clouds into one padded batch, runs the model
once per frame and slices the outputs back.

Speed comes from three things the port makes possible:

* **Static shapes** - the batch is padded to the next bucket size and
  every cloud to ``n_points`` rows, so each bucket's forward can be
  captured as a CUDA graph and replayed (one launch instead of ~6,500).
* **Fewer point tokens** - the release recipe repeats the returns up to
  1,024 rows; Waymo persons have ~200, so 512 rows keep the accuracy
  (+0.8 mm MPJPE) while the attention over the points costs a quarter.
* **Half precision** - optional autocast over the network; the mesh IK
  stays in float32.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from lidar_bedlam.models.lidar_hmr.net import LidarHmr, load_lidar_hmr

DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 48, 64)
#: outputs returned per person
OUTPUT_KEYS = ("mesh_refine", "pose_theta", "pose_beta", "trans", "pose")


@dataclass
class FramePrediction:
    """Meshes of every person of a frame, in the input frame."""

    vertices: NDArray[np.float32]  # (P, 6890, 3)
    theta: NDArray[np.float32]  # (P, 72) axis-angle, root first
    betas: NDArray[np.float32]  # (P, 10)
    joints15: NDArray[np.float32]  # (P, 15, 3) the PRN keypoints
    roots: NDArray[np.float32]  # (P, 3) centre each mesh was fitted around
    batch: int  # bucket size the frame was padded to
    seconds: float  # wall time of the model call


@dataclass
class _Graph:
    """A captured forward for one bucket."""

    graph: torch.cuda.CUDAGraph
    inputs: Tensor
    outputs: dict[str, Tensor]


@dataclass
class FastLidarHmr:
    """Frame-level runner around :class:`LidarHmr`.

    ``n_points`` rows per person (random subset or repeats, like the
    original), ``buckets`` the batch sizes with their own CUDA graph;
    larger frames fall back to chunks of the largest bucket.
    ``half`` runs the network (not the IK) under float16 autocast.
    """

    bundle: Path
    n_points: int = 512
    device: str = "cuda"
    buckets: tuple[int, ...] = DEFAULT_BUCKETS
    use_graphs: bool = True
    half: bool = False
    seed: int = 0
    model: LidarHmr = field(init=False)
    _graphs: dict[int, _Graph] = field(init=False, default_factory=dict)
    _pool: Any = field(init=False, default=None)
    _rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.model = load_lidar_hmr(self.bundle, self.n_points, self.device)
        self.buckets = tuple(sorted(self.buckets))
        self._rng = np.random.default_rng(self.seed)
        if self.use_graphs and not torch.cuda.is_available():
            self.use_graphs = False

    # ---------------------------------------------------------- model call
    def _run(self, pcd: Tensor) -> dict[str, Tensor]:
        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=self.half, cache_enabled=False
        ):
            out = self.model(pcd)
        return {k: out[k].float() for k in OUTPUT_KEYS}

    def _capture(self, batch: int) -> _Graph:
        static = torch.zeros(batch, self.n_points, 3, device=self.device)
        static.normal_(0.0, 0.3)
        stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(3):  # warm-up: allocator and cudnn choices
                self._run(static)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # one memory pool for every bucket: the graphs never run at the
        # same time, so the pool holds the largest, not the sum
        if self._pool is None:
            self._pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, pool=self._pool), torch.no_grad():
            outputs = self._run(static)
        return _Graph(graph, static, outputs)

    def warm_up(self, buckets: tuple[int, ...] | None = None) -> None:
        """Capture the graphs now (first call per bucket is slow)."""
        for b in buckets or self.buckets:
            if b not in self._graphs and self.use_graphs:
                self._graphs[b] = self._capture(b)

    def bucket_for(self, n: int) -> int:
        """Bucket a frame of ``n`` persons runs in."""
        for b in self.buckets:
            if n <= b:
                return b
        return self.buckets[-1]

    @torch.no_grad()
    def forward(self, pcd: Tensor) -> dict[str, Tensor]:
        """Outputs for pcd (P, n_points, 3) in the model frame."""
        n = pcd.shape[0]
        if n > self.buckets[-1]:
            chunks = torch.split(pcd, self.buckets[-1])
            parts = [self.forward(c) for c in chunks]
            return {k: torch.cat([p[k] for p in parts]) for k in OUTPUT_KEYS}
        b = self.bucket_for(n)
        pad = pcd[-1:].expand(b - n, -1, -1)
        full = torch.cat([pcd, pad]) if b > n else pcd
        if not self.use_graphs:
            return {k: v[:n] for k, v in self._run(full).items()}
        if b not in self._graphs:
            self._graphs[b] = self._capture(b)
        g = self._graphs[b]
        g.inputs.copy_(full)
        g.graph.replay()
        return {k: v[:n].clone() for k, v in g.outputs.items()}

    # ---------------------------------------------------------- frame API
    def fix_points(
        self, points: NDArray[np.floating[Any]]
    ) -> NDArray[np.float32]:
        """Exactly ``n_points`` rows: random subset or repeats."""
        n = len(points)
        if n >= self.n_points:
            pick = self._rng.choice(n, self.n_points, replace=False)
            return points[pick].astype(np.float32)
        extra = self._rng.choice(n, self.n_points - n, replace=True)
        return np.concatenate([points, points[extra]]).astype(np.float32)

    def predict(
        self,
        clouds: list[NDArray[np.floating[Any]]],
        roots: NDArray[np.floating[Any]] | None = None,
    ) -> FramePrediction:
        """Fit every cloud (z-up frame, metres); ``roots`` are the box
        centres to fit around, default the extent centre of each cloud."""
        if not clouds:
            msg = "predict needs at least one cloud"
            raise ValueError(msg)
        if roots is None:
            roots = np.stack([(c.max(0) + c.min(0)) / 2.0 for c in clouds])
        roots32 = np.asarray(roots, dtype=np.float32)
        batch = np.stack(
            [
                self.fix_points(c - r)
                for c, r in zip(clouds, roots32, strict=True)
            ]
        )
        t0 = time.perf_counter()
        pcd = torch.from_numpy(batch).to(self.device, non_blocking=True)
        out = self.forward(pcd)
        cpu = {k: v.cpu().numpy() for k, v in out.items()}
        seconds = time.perf_counter() - t0
        return FramePrediction(
            vertices=cpu["mesh_refine"] + roots32[:, None],
            theta=cpu["pose_theta"],
            betas=cpu["pose_beta"],
            joints15=cpu["pose"] + roots32[:, None],
            roots=roots32,
            batch=self.bucket_for(len(clouds)),
            seconds=seconds,
        )

    # ---------------------------------------------------------- benchmark
    def benchmark(
        self, batches: tuple[int, ...] | None = None, repeats: int = 20
    ) -> dict[int, float]:
        """Median wall milliseconds of ``forward`` per batch size,
        including the host-device copies of inputs and outputs."""
        result: dict[int, float] = {}
        for b in batches or self.buckets:
            pcd = torch.randn(b, self.n_points, 3) * 0.3
            times = []
            for i in range(repeats + 3):
                torch.cuda.synchronize()
                t = time.perf_counter()
                out = self.forward(pcd.to(self.device))
                _ = {k: v.cpu() for k, v in out.items()}
                torch.cuda.synchronize()
                if i >= 3:
                    times.append((time.perf_counter() - t) * 1000)
            result[b] = float(np.median(times))
        return result
