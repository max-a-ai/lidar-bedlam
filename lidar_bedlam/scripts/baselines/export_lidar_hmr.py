"""Export the LiDAR-HMR release weights and graph constants for the port.

Runs in the ``lidar-hmr`` conda environment (the only place the vendored
model imports) and writes one bundle that the pure-PyTorch port in
``lidar_bedlam.models.lidar_hmr`` loads without pointops, torch_geometric
or the vendored code::

    ~/miniconda3/envs/lidar-hmr/bin/python \\
        lidar_bedlam/scripts/baselines/export_lidar_hmr.py \\
        --out resources/pretrained-checkpoints/lidar-hmr/lidar_hmr_port.pt

The bundle holds the filtered state dict (training-only modules dropped),
the dense mesh adjacency of every graphormer level, the coarse-to-fine
vertex maps, the SMPL buffers of the mesh IK and reference inputs plus
outputs on real Waymo person clouds, which ``tests/test_lidar_hmr_port.py``
replays to prove the port equals the original.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lidar_bedlam.scripts.baselines import run_lidar_hmr as orig  # noqa: E402
from lidar_bedlam.scripts.baselines.common import (  # noqa: E402
    list_shards,
    load_shard,
)

#: state-dict prefixes of modules the inference path never touches
DROPPED_PREFIXES = ("pmg.smpl.", "pmg.smpl_param_regressor.", "smpl_.")
DROPPED_PARTS = (".bert.pooler.", ".skip_conv.")
#: reference clouds and point counts replayed by the port test
REF_RECORDS = 8
REF_POINTS = (1024, 512)


def _reference_clouds(shards: Path, n_points: int, seed: int) -> Any:
    """Model inputs of the first records with returns, their recipe."""
    import torch

    data = load_shard(list_shards(shards, "waymo_val_*.npz")[0], points=True)
    rng = np.random.default_rng(seed)
    clouds = []
    for p in data["points"]:
        if len(p) == 0:
            continue
        p = p.astype(np.float64) @ orig.CAM_TO_ZUP.T
        root = (p.max(0) + p.min(0)) / 2.0
        orig.N_POINTS = n_points
        clouds.append(orig.fix_points(p - root, rng))
        if len(clouds) == REF_RECORDS:
            break
    return torch.from_numpy(np.stack(clouds)).float()


def _reference_outputs(model: Any, pcd: Any) -> dict[str, Any]:
    """Final and intermediate tensors of the original on ``pcd``."""
    import torch

    grabbed: dict[str, Any] = {}

    def keep(name: str) -> Any:
        def hook(_m: Any, _inp: Any, out: Any) -> None:
            grabbed[name] = out

        return hook

    handles = [
        model.pmg.pct_pose.encoder.register_forward_hook(keep("encoder")),
        model.pmg.pct_pose.register_forward_hook(keep("prn")),
        model.pmg.register_forward_hook(keep("pmg")),
    ]
    with torch.no_grad():
        ret = model(pcd.cuda())
    for h in handles:
        h.remove()
    seg, feat = grabbed["encoder"]
    b, n = pcd.shape[:2]
    out = {
        "enc_seg": seg.reshape(b, n, -1),
        "enc_feat": feat.reshape(b, n, -1),
        "pose_r": grabbed["prn"]["pose_r"],
        "pose": grabbed["prn"]["pose"],
        "mesh_out": grabbed["pmg"]["mesh_out"],
        "vert_feat": grabbed["pmg"]["vert_feat"],
        "mesh_refine": ret["mesh_refine"],
        "theta": ret["pose_theta"],
        "betas": ret["pose_beta"],
        "trans": ret["trans"],
    }
    return {k: v.detach().float().cpu() for k, v in out.items()}


def export(out: Path, shards: Path, seed: int) -> None:
    """Write the bundle."""
    import torch

    model = orig.load_model()
    pmg = model.pmg
    state = {
        k: v.cpu()
        for k, v in model.state_dict().items()
        if not k.startswith(DROPPED_PREFIXES)
        and not any(p in k for p in DROPPED_PARTS)
    }
    levels = len(pmg.p2m_)  # 7 coarse-to-fine levels, then the mesh layer
    adj = [pmg.graphs[-i - 1].to_dense().cpu() for i in range(levels)]
    adj.append(pmg.graphs[2].to_dense().cpu())
    par_index = [
        torch.from_numpy(np.asarray(pmg.par_index[-i - 1])).long()
        for i in range(levels)
    ]
    first_child = [
        torch.from_numpy(np.asarray(pmg.indexes[-i - 1])).long()
        for i in range(levels)
    ]
    smpl = model.smpl_
    smpl_buffers = {
        "v_template": smpl.v_template,
        "shapedirs": smpl.shapedirs,
        "posedirs": smpl.posedirs,
        "J_regressor": smpl.J_regressor,
        "parents": smpl.parents,
        "children_map": smpl.children_map,
        "lbs_weights": smpl.lbs_weights,
        "faces": smpl.faces_tensor,
    }
    smpl_buffers = {k: v.cpu() for k, v in smpl_buffers.items()}
    # per-joint vertex sets come as boolean masks over the 6,890 vertices
    indx_vert = [
        torch.from_numpy(np.flatnonzero(np.asarray(ix))).long()
        for ix in smpl.indx_vert
    ]
    ref: dict[str, Any] = {}
    for n in REF_POINTS:
        pcd = _reference_clouds(shards, n, seed)
        ref[f"pcd_{n}"] = pcd
        ref[f"out_{n}"] = _reference_outputs(model, pcd)
    dropped = sorted(set(model.state_dict()) - set(state))
    bundle: dict[str, Any] = {
        "state": state,
        "adj": adj,
        "par_index": par_index,
        "first_child": first_child,
        "smpl": smpl_buffers,
        "indx_vert": indx_vert,
        "ref": ref,
        "meta": {
            "source": str(orig.CHECKPOINT),
            "source_md5": hashlib.md5(  # noqa: S324 - provenance only
                orig.CHECKPOINT.read_bytes()
            ).hexdigest(),
            "dropped_keys": sorted(set(model.state_dict()) - set(state)),
        },
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out)
    n_param = sum(v.numel() for v in state.values())
    sys.stdout.write(
        f"wrote {out}: {len(state)} tensors ({n_param / 1e6:.1f} M values), "
        f"{len(dropped)} keys dropped, "
        f"levels {[a.shape[0] for a in adj]}\n"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=orig.CHECKPOINT.with_name("lidar_hmr_port.pt"),
    )
    ap.add_argument(
        "--shards",
        type=Path,
        default=orig.REPO_ROOT / "resources/data/generated/real/v1",
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    export(args.out.resolve(), args.shards.resolve(), args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
