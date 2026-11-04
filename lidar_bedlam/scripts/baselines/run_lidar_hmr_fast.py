"""The LiDAR-HMR port on our person clouds: predictions and latency.

Runs in the repo environment (no conda, no pointops). ``predict`` writes
the same camera-frame mesh file as ``run_lidar_hmr.py`` so that
``score_baselines.py`` scores the port with the paper protocol::

    uv run python lidar_bedlam/scripts/baselines/run_lidar_hmr_fast.py \\
        predict --shards resources/data/generated/real/v1 \\
        --pattern "waymo_val_*.npz" --n-points 512 \\
        --out outputs/baselines/lidar-hmr-fast-n512/waymo_val.npz

``bench`` prints wall milliseconds per frame against the number of
pedestrians, eager and CUDA-graph, float32 and float16::

    uv run python lidar_bedlam/scripts/baselines/run_lidar_hmr_fast.py \\
        bench --n-points 512 --budget-ms 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lidar_bedlam.scripts.baselines.common import (  # noqa: E402
    Predictions,
    Timer,
    list_shards,
    load_shard,
)
from lidar_bedlam.scripts.baselines.run_lidar_hmr import (  # noqa: E402
    CAM_TO_ZUP,
    CHECKPOINT,
    SMPL_DIR,
)

BUNDLE = CHECKPOINT.with_name("lidar_hmr_port.pt")


def _runner(args: argparse.Namespace) -> Any:
    from lidar_bedlam.models.lidar_hmr.runner import FastLidarHmr

    return FastLidarHmr(
        bundle=args.bundle,
        n_points=args.n_points,
        use_graphs=not args.eager,
        half=args.half,
        seed=args.seed,
    )


def predict(args: argparse.Namespace) -> None:
    """Predict every record with returns; the file matches the original
    runner's so both score identically."""
    import smplx
    import torch
    from scipy.spatial.transform import Rotation

    shards = list_shards(args.shards, args.pattern)
    if not shards:
        msg = f"no shards for {args.pattern} in {args.shards}"
        raise SystemExit(msg)
    runner = _runner(args)
    smpl = smplx.create(
        str(SMPL_DIR), model_type="smpl", gender="neutral", num_betas=10
    )
    regressor = smpl.J_regressor.double().numpy()
    v_template = smpl.v_template.double().numpy()
    shapedirs = smpl.shapedirs.double().numpy()[:, :, :10]
    preds = Predictions()
    timer = Timer()
    skipped = 0
    for shard in shards:
        data = load_shard(shard, points=True)
        keep = [i for i, p in enumerate(data["points"]) if len(p) > 0]
        skipped += len(data["key"]) - len(keep)
        for start in range(0, len(keep), args.batch_size):
            rows = keep[start : start + args.batch_size]
            clouds = [
                data["points"][i].astype(np.float64) @ CAM_TO_ZUP.T
                for i in rows
            ]
            timer.start()
            frame = runner.predict(clouds)
            torch.cuda.synchronize()
            timer.stop(len(rows))
            verts = frame.vertices.astype(np.float64) @ CAM_TO_ZUP
            betas = frame.betas.astype(np.float64)
            theta = frame.theta.astype(np.float64).reshape(-1, 24, 3)
            r_cam = (
                CAM_TO_ZUP.T @ Rotation.from_rotvec(theta[:, 0]).as_matrix()
            )
            aa = Rotation.from_matrix(r_cam).as_rotvec()
            v_shaped = v_template + np.einsum("bl,vkl->bvk", betas, shapedirs)
            rest_pelvis = np.einsum("v,bvk->bk", regressor[0], v_shaped)
            joints = np.einsum("jv,nvk->njk", regressor, verts)
            preds.add(
                data["key"][rows],
                verts,
                joints[:, 0] - rest_pelvis,
                aa,
                betas,
                n_points=np.array([len(data["points"][i]) for i in rows]),
            )
        sys.stdout.write(
            f"{shard.name}: {timer.samples} done, {timer.rate:.0f} samples/s\n"
        )
        sys.stdout.flush()
    preds.save(
        args.out,
        method=f"lidar-hmr-fast-n{args.n_points}"
        + ("-fp16" if args.half else ""),
        mirror=0,
        seconds=timer.seconds,
        samples=timer.samples,
        skipped_no_points=skipped,
        n_points=args.n_points,
        half=int(args.half),
        cuda_graphs=int(not args.eager),
    )
    sys.stdout.write(
        f"wrote {args.out}: {timer.samples} samples ({skipped} without points "
        f"skipped), {timer.seconds:.1f} s model time ({timer.rate:.0f}/s)\n"
    )


def bench(args: argparse.Namespace) -> None:
    """Latency table per batch size for the requested variants."""
    import torch

    variants = []
    for eager in (True, False):
        for half in (False, True):
            if args.eager and not eager:
                continue
            if half and not args.half:
                continue
            variants.append((eager, half))
    sizes = tuple(int(b) for b in args.batches.split(","))
    rows: dict[str, dict[int, float]] = {}
    for eager, half in variants:
        from lidar_bedlam.models.lidar_hmr.runner import FastLidarHmr

        runner = FastLidarHmr(
            bundle=args.bundle,
            n_points=args.n_points,
            buckets=sizes,
            use_graphs=not eager,
            half=half,
        )
        name = f"{'eager' if eager else 'graph'}-{'fp16' if half else 'fp32'}"
        rows[name] = runner.benchmark(sizes, repeats=args.repeats)
        fit = max(
            (b for b, ms in rows[name].items() if ms <= args.budget_ms),
            default=0,
        )
        sys.stdout.write(
            f"{name:12s} "
            + " ".join(f"B={b}:{ms:6.1f}" for b, ms in rows[name].items())
            + f"  | fits {fit} persons in {args.budget_ms:.0f} ms\n"
        )
        sys.stdout.flush()
        del runner
        torch.cuda.empty_cache()
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(0),
                    "n_points": args.n_points,
                    "budget_ms": args.budget_ms,
                    "ms_per_batch": rows,
                },
                indent=1,
            )
        )
        sys.stdout.write(f"wrote {args.json}\n")


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "bench"):
        p = sub.add_parser(name)
        p.add_argument("--bundle", type=Path, default=BUNDLE)
        p.add_argument("--n-points", type=int, default=512)
        p.add_argument("--eager", action="store_true", help="no CUDA graphs")
        p.add_argument("--half", action="store_true", help="float16 autocast")
        p.add_argument("--seed", type=int, default=0)
    p = sub.choices["predict"]
    p.add_argument("--shards", type=Path, required=True)
    p.add_argument("--pattern", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p = sub.choices["bench"]
    p.add_argument("--batches", default="1,2,4,8,16,32,48,64")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--budget-ms", type=float, default=100.0)
    p.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "predict":
        args.shards = args.shards.resolve()
        args.out = args.out.resolve()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        predict(args)
    else:
        bench(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
