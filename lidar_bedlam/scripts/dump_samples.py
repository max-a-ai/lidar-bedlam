"""Predict the board's five fixed records for finished runs, where the
checkpoints are.

Writes ``<out-dir>/<run>-samples.json`` per run: the mesh (int16 mm about
the record's label centre) and the per-record errors of ``last.pt`` on the
records ``build_board`` draws, plus the fingerprint of those records. The
board reads these files instead of pulling checkpoints, so a run costs
about 0.3 MB of transfer instead of 372 MB. ``eval_runs.sbatch`` calls it
after every evaluation; ``SAMPLES_ONLY=1`` runs only this step.

    uv run python lidar_bedlam/scripts/dump_samples.py \
        --runs "m-main-v3-40k-000 d-cam-only-000"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from lidar_bedlam.body.smpl import SmplModel
from lidar_bedlam.scripts import build_scoreboard as sb
from lidar_bedlam.scripts.build_board import (
    _fingerprint,
    run_meshes,
    shared_samples,
)
from lidar_bedlam.scripts.build_sample_board import config_of
from lidar_bedlam.train.config import load_config


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="space-separated run names")
    ap.add_argument("--root", type=Path, default=Path("outputs"))
    ap.add_argument("--configs", type=Path, default=Path("configs"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    runs = [
        r
        for r in args.runs.split()
        if args.force or not (args.out_dir / f"{r}-samples.json").exists()
    ]
    if not runs:
        sys.stdout.write("samples: nothing to do\n")
        return 0
    main_cfg = load_config(config_of(sb.MAIN_RUN[0], args.configs))
    smpl = SmplModel(Path(main_cfg.body_models))
    batches, sources = shared_samples(args.configs, smpl)
    fp = _fingerprint(sources)
    dev = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        run_dir = args.root / run
        if not (run_dir / "last.pt").exists():
            sys.stdout.write(f"samples {run}: no last.pt, skipped\n")
            continue
        out: dict[str, object] = {"run": run, "fp": fp}
        try:
            out["q"] = run_meshes(
                run_dir, run, args.configs, batches, sources, smpl, dev
            )
        except Exception as e:  # noqa: BLE001 - one broken run must not stop the rest
            out["note"] = f"model could not be rebuilt: {e}"[:300]
        (args.out_dir / f"{run}-samples.json").write_text(
            json.dumps(out, separators=(",", ":"))
        )
        status = "ok" if "q" in out else out["note"]
        sys.stdout.write(f"samples {run}: {status}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
