"""The training loop: DDP-ready, resumable, wandb-logged.

Design:
- one process per GPU (``torchrun``); rank 0 logs and checkpoints
- ``last.pt`` every ``checkpoint_every_steps`` and on SIGUSR1 (Slurm sends
  it before the wall-time limit), ``best.pt`` on the best validation
  box mAP of the primary set; ``resume()`` restores model, optimiser,
  schedule, step
  and sampler seed, so a re-queued job continues where it stopped
- wandb runs in the mode of the config (``offline`` on clusters without
  internet; sync from the login node afterwards)
"""

from __future__ import annotations

import json
import math
import os
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from lidar_bedlam.body.smpl import SmplModel
from lidar_bedlam.data.shards import ShardDataset, ShardDatasetConfig
from lidar_bedlam.data.torch_dataset import Item
from lidar_bedlam.lidar.augment import PointAugmentConfig
from lidar_bedlam.losses.pose_prior import PosePrior
from lidar_bedlam.losses.smpl import FusionLoss, LossWeights
from lidar_bedlam.metrics.protocol import (
    MetricSummary,
    sample_metrics,
    summarize,
)
from lidar_bedlam.models.fusion import ModelConfig, SelectiveFusionModel
from lidar_bedlam.models.selective_attention import SelectiveDecoder
from lidar_bedlam.models.vit import VIT_H
from lidar_bedlam.train.config import SourceConfig, TrainConfig, to_dict
from lidar_bedlam.train.modality import (
    drop_modalities,
    force_modality,
    modality_diagnostics,
)
from lidar_bedlam.train.sampler import MixtureBatchSampler, concat
from lidar_bedlam.utils.eval_vis import eval_figures

TENSOR_KEYS = (
    "image", "tokens", "points", "points_valid", "intrinsics", "has_image",
    "has_points",
    "has_smpl", "global_orient", "body_pose", "betas", "transl", "joints3d",
    "joints3d_valid", "kp2d", "has_kp2d", "box3d", "has_box3d",
)  # fmt: skip


def source_shards(src: SourceConfig) -> list[Path]:
    """Shard files of a source (sorted, optionally truncated)."""
    files = sorted(p for d in src.dirs for p in Path(d).glob(src.pattern))
    files = [
        f
        for f in files
        if not f.name.endswith("stats.npz") and ".fit." not in f.name
    ]  # side files (stats, pseudo-fit errors) are not shards
    if src.max_shards:
        files = files[: src.max_shards]
    return files


def build_dataset(
    src: SourceConfig, cfg: TrainConfig, train: bool
) -> ShardDataset:
    """ShardDataset of one source."""
    ds_cfg = ShardDatasetConfig(
        variant=src.variant,
        n_points=cfg.data.n_points,
        use_augmented_image=cfg.data.use_augmented_image if train else 0.0,
        point_augment=PointAugmentConfig()
        if (train and cfg.data.point_augment)
        else None,
        require_tokens=cfg.data.require_tokens,
        seed=cfg.seed,
    )
    return ShardDataset(source_shards(src), ds_cfg)


TOKENIZER_FILE = "tokenhmr_tokenizer.pt"  # next to the body models
BEV_WEIGHTS_FILE = "heal_pointpillars.pth"  # HEAL OPV2V LiDAR checkpoint


def build_model(cfg: TrainConfig) -> SelectiveFusionModel:
    """Model from the config, with the gate mode applied."""
    m = cfg.model
    model = SelectiveFusionModel(
        ModelConfig(
            vit=VIT_H,
            dim=m.dim,
            num_heads=m.num_heads,
            num_layers=m.num_layers,
            point_tokens=m.point_tokens,
            point_knn=m.point_knn,
            smpl_model_dir=Path(cfg.body_models),
            init_depth_m=m.init_depth_m,
            transl_anchor=m.transl_anchor,
            use_backbone=m.use_backbone,
            pose_head=m.pose_head,
            tokenizer_path=Path(cfg.body_models) / TOKENIZER_FILE,
            trunk=m.trunk,
            bev_weights=Path(cfg.body_models) / BEV_WEIGHTS_FILE,
            bev_window=m.bev_window,
            bev_roi=m.bev_roi,
            bev_finetune=m.bev_finetune,
            camera_token=m.camera_token,
            normalised_depth=m.normalised_depth,
        )  # fmt: skip
    )
    if model.decoder is not None:
        assert isinstance(model.decoder, SelectiveDecoder)
        model.decoder.set_gate_mode(m.gate_mode)
    return model


def load_init_weights(
    model: nn.Module, path: Path, skip: tuple[str, ...] = ()
) -> tuple[int, int]:
    """Warm-start ``model`` from a checkpoint's weights (not strict).

    Tensors whose name starts with one of ``skip`` keep their
    initialisation. Returns how many of the model's tensors were left at
    init and how many checkpoint tensors the model does not have.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)
    weights = state.get("model", state)
    weights = {
        k.removeprefix("module."): v
        for k, v in weights.items()
        if not k.removeprefix("module.").startswith(skip)
    }
    missing, unexpected = model.load_state_dict(weights, strict=False)
    return len(missing), len(unexpected)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Move tensors, keep strings."""
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, Tensor) else v)
        for k, v in batch.items()
    }


def tensors_only(batch: dict[str, Any]) -> dict[str, Tensor]:
    """The tensor entries (what the model and losses take)."""
    return {k: v for k, v in batch.items() if isinstance(v, Tensor)}


class Trainer:
    """Owns model, data, optimiser and the run directory."""

    def __init__(self, cfg: TrainConfig, run_dir: Path, run_name: str) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.run_name = run_name
        self.val_modality: dict[str, str] = {}  # val source -> kept sensor
        self.rank = int(os.environ.get("RANK", "0"))
        self.world = int(os.environ.get("WORLD_SIZE", "1"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        self.device = (
            torch.device("cuda", self.local_rank)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        if self.world > 1:
            torch.distributed.init_process_group(
                "nccl" if self.device.type == "cuda" else "gloo"
            )
            torch.cuda.set_device(self.device)
        torch.manual_seed(cfg.seed + self.rank)
        self.model = build_model(cfg).to(self.device)
        if cfg.init_from:
            # the translation head's bias is a log depth in the old
            # parameterisation; with normalised depth it starts fresh
            skip = (
                ("heads.transl_head.",) if cfg.model.normalised_depth else ()
            )
            n_missing, n_unexpected = load_init_weights(
                self.model, Path(cfg.init_from), skip
            )
            self._log(
                f"warm start from {cfg.init_from}: {n_missing} tensors "
                f"left at init, {n_unexpected} ignored"
            )
        self.ddp: nn.Module = (
            DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank]
                if self.device.type == "cuda"
                else None,
                # the gate ablations leave the gate MLP or one attention
                # stream without gradient, and the clothing offset only gets
                # one from the chamfer term; DDP must tolerate that
                find_unused_parameters=(
                    cfg.model.gate_mode != "learned"
                    or cfg.loss.lidar_chamfer <= 0
                ),
            )
            if self.world > 1
            else self.model
        )
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=cfg.optim.amp and self.device.type == "cuda"
        )
        faces = (
            torch.as_tensor(np.asarray(self.model.smpl.faces, dtype=np.int64))
            if self.model.smpl is not None
            else None
        )
        prior = (
            PosePrior(Path(cfg.body_models) / "pose_prior_bedlam.npz")
            if cfg.loss.pose_prior > 0
            else None
        )
        tokenizer = None
        if cfg.loss.token_prior > 0:
            from lidar_bedlam.body.pose_tokenizer import PoseTokenizer

            tokenizer = getattr(self.model, "tokenizer", None)
            if tokenizer is None:
                tokenizer = PoseTokenizer.load(
                    Path(cfg.body_models) / TOKENIZER_FILE
                ).to(self.device)
        self.loss_fn = FusionLoss(
            LossWeights(**asdict(cfg.loss)),
            smpl=self.model.smpl,
            faces=faces,
            prior=prior,
            tokenizer=tokenizer,
        )
        self.smpl_eval = SmplModel(Path(cfg.body_models))
        self.step = 0
        self.steps_per_epoch = 1
        self.best = math.inf
        self.best_mpjpe: dict[str, float] = {}  # per validation source
        self.evals_since_improve = 0
        self.early_stop = False
        self.stop_requested = False
        self.wandb: Any = None
        signal.signal(signal.SIGUSR1, self._on_signal)
        n_train = sum(p.numel() for p in params) / 1e6
        self._log(
            f"rank {self.rank}/{self.world} device {self.device} "
            f"trainable params {n_train:.1f} M"
        )

    # -- plumbing --------------------------------------------------------

    @property
    def is_main(self) -> bool:
        """Whether this process logs and checkpoints."""
        return self.rank == 0

    def _log(self, msg: str) -> None:
        if self.is_main:
            print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    def _on_signal(self, *_: object) -> None:
        self._log("SIGUSR1 received: checkpoint and stop")
        self.stop_requested = True

    def lr_at(self, step: int) -> float:
        """Linear warm-up then cosine decay to 5 % of the peak."""
        o = self.cfg.optim
        if step < o.warmup_steps:
            return o.lr * (step + 1) / o.warmup_steps
        t = (step - o.warmup_steps) / max(1, o.max_steps - o.warmup_steps)
        return o.lr * (
            0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
        )

    # -- data ------------------------------------------------------------

    def train_loader(
        self, start_step: int, sets: list[ShardDataset]
    ) -> DataLoader[Item]:
        """Mixture loader over ``sets`` that resumes at ``start_step``."""
        cfg = self.cfg
        sampler = MixtureBatchSampler(
            [len(d) for d in sets], [s.weight for s in cfg.data.train],
            cfg.optim.batch_size, cfg.optim.max_steps - start_step,
            seed=cfg.seed + start_step, rank=self.rank, world_size=self.world,
        )  # fmt: skip
        self._log(
            "train sources: "
            + ", ".join(
                f"{s.name}={len(d)}"
                for s, d in zip(cfg.data.train, sets, strict=True)
            )
        )
        return DataLoader(
            concat(sets),
            batch_sampler=sampler,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
            persistent_workers=cfg.data.num_workers > 0,
        )

    def val_loaders(self) -> dict[str, DataLoader[Item]]:
        """One loader per validation source (rank 0 only evaluates)."""
        out: dict[str, DataLoader[Item]] = {}
        for s in self.cfg.data.val:
            self.val_modality[s.name] = s.modality
            ds = build_dataset(s, self.cfg, train=False)
            n = min(len(ds), self.cfg.data.val_max_samples)
            subset = torch.utils.data.Subset(ds, list(range(n)))
            out[s.name] = DataLoader(
                subset,
                batch_size=64,
                num_workers=min(4, self.cfg.data.num_workers),
            )
        return out

    def figure_loaders(self) -> dict[str, DataLoader[Item]]:
        """Extra sources drawn for the figures only: three records spread
        over the synthetic (BEDLAM) training source, so the val plot also
        shows the domain the model trains on."""
        out: dict[str, DataLoader[Item]] = {}
        for s in self.cfg.data.train:
            if s.name != "synth":
                continue
            ds = build_dataset(s, self.cfg, train=False)
            idx = sorted({(j * len(ds)) // 3 for j in range(min(3, len(ds)))})
            subset = torch.utils.data.Subset(ds, idx)
            out["bedlam"] = DataLoader(subset, batch_size=3, num_workers=0)
            break
        return out

    # -- checkpoints -----------------------------------------------------

    def save(self, name: str) -> None:
        """Write a checkpoint (rank 0)."""
        if not self.is_main:
            return
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "best": self.best,
            "best_mpjpe": self.best_mpjpe,
            "evals_since_improve": self.evals_since_improve,
            "config": to_dict(self.cfg),
            "run_name": self.run_name,
        }
        tmp = self.run_dir / f"{name}.tmp"
        torch.save(state, tmp)
        tmp.replace(self.run_dir / f"{name}.pt")
        self._log(f"saved {name}.pt at step {self.step}")

    def resume(self) -> bool:
        """Load ``last.pt`` if it exists; returns whether it did."""
        path = self.run_dir / "last.pt"
        if not path.exists():
            return False
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = int(state["step"])
        self.best = float(state["best"])
        self.best_mpjpe = dict(state.get("best_mpjpe", {}))
        self.evals_since_improve = int(state.get("evals_since_improve", 0))
        self._log(f"resumed from step {self.step}")
        return True

    # -- evaluation ------------------------------------------------------

    @torch.no_grad()
    def evaluate(
        self, loaders: dict[str, DataLoader[Item]]
    ) -> dict[str, MetricSummary]:
        """Metrics per validation source."""
        self.model.eval()
        results: dict[str, MetricSummary] = {}
        for name, loader in loaders.items():
            samples = []
            modality = self.val_modality.get(name, "both")
            for batch in loader:
                b = to_device(batch, self.device)
                b = force_modality(b, modality)
                pred = self.model(tensors_only(b))
                samples.extend(sample_metrics(pred, b, self.smpl_eval))
            results[name] = summarize(samples)
        self.model.train()
        return results

    # -- training --------------------------------------------------------

    def fit(self) -> None:
        """Run to ``max_steps`` / ``max_epochs`` (or until SIGUSR1)."""
        cfg = self.cfg
        self.resume()
        sets = [build_dataset(s, cfg, train=True) for s in cfg.data.train]
        self.steps_per_epoch = max(
            1, math.ceil(sum(len(d) for d in sets) / cfg.optim.batch_size)
        )
        if cfg.optim.max_epochs > 0:
            cfg.optim.max_steps = math.ceil(
                cfg.optim.max_epochs * self.steps_per_epoch
            )
        self._log(
            f"{self.steps_per_epoch} steps per epoch, "
            f"{cfg.optim.max_steps / self.steps_per_epoch:.1f} epochs "
            f"= {cfg.optim.max_steps} steps"
        )
        if self.step >= cfg.optim.max_steps:
            self._log("already finished")
            return
        if self.is_main:
            (self.run_dir / "config.json").write_text(
                json.dumps(to_dict(cfg), indent=1)
            )
            if self.wandb is None:
                self.wandb = self._init_wandb()
        loader = self.train_loader(self.step, sets)
        val = self.val_loaders() if self.is_main else {}
        self.model.train()
        t0 = time.time()
        for batch in loader:
            if self.stop_requested:
                break
            b = to_device(batch, self.device)
            b = drop_modalities(
                b, cfg.data.drop_image_p, cfg.data.drop_points_p
            )
            lr = self.lr_at(self.step)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            with torch.autocast(
                self.device.type,
                dtype=torch.bfloat16,
                enabled=cfg.optim.amp and self.device.type == "cuda",
            ):
                pred = self.ddp(tensors_only(b))
            pred = {k: v.float() for k, v in pred.items()}
            total, parts = self.loss_fn(pred, tensors_only(b))
            if not torch.isfinite(total):
                bad = {
                    k: float(v)
                    for k, v in parts.items()
                    if not torch.isfinite(v)
                }
                msg = f"non-finite loss at step {self.step}: {bad}"
                self._log(msg)
                raise RuntimeError(msg)
            self.optimizer.zero_grad(set_to_none=True)
            scaled: Tensor = self.scaler.scale(total)
            scaled.backward()  # type: ignore[no-untyped-call]
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), cfg.optim.grad_clip
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.step += 1
            if self.step % 50 == 0:
                dt = (time.time() - t0) / 50
                mem = (
                    torch.cuda.max_memory_allocated(self.device) / 2**30
                    if self.device.type == "cuda"
                    else 0.0
                )
                self._log(
                    f"step {self.step}/{cfg.optim.max_steps} "
                    f"ep {self.epoch:.2f} "
                    f"loss {float(total):.4f} lr {lr:.2e} "
                    f"{dt:.2f} s/step "
                    f"{cfg.optim.batch_size / dt:.0f} samples/s "
                    f"peak {mem:.1f} GiB/gpu"
                )
                t0 = time.time()
                self._wandb_log(
                    {
                        "train/loss": float(total),
                        "train/lr": lr,
                        "perf/step_s": dt,
                        "perf/samples_per_s": cfg.optim.batch_size / dt,
                        "perf/peak_mem_gib": mem,
                        **{f"train/{k}": float(v) for k, v in parts.items()},
                        **modality_diagnostics(pred, tensors_only(b)),
                    }
                )
            if (
                self.step % cfg.optim.eval_every_steps == 0
                or self.step == cfg.optim.max_steps
            ):
                self._eval_and_track(val)
                if self.world > 1:  # rank 0 decides, every rank must break
                    flag = torch.tensor(
                        [int(self.early_stop)], device=self.device
                    )
                    torch.distributed.broadcast(flag, src=0)
                    self.early_stop = bool(flag.item())
                if self.early_stop:
                    break
            if self.step % cfg.optim.checkpoint_every_steps == 0:
                self.save("last")
        self.save("last")
        if self.is_main and (
            self.step >= cfg.optim.max_steps or self.early_stop
        ):
            (self.run_dir / "DONE").write_text(f"{self.step}\n")
            self._log(
                f"finished (early stop at step {self.step})"
                if self.early_stop
                else "finished"
            )
        if self.wandb is not None:
            self.wandb.finish()
        if self.world > 1:
            torch.distributed.destroy_process_group()

    def _eval_and_track(self, val: dict[str, DataLoader[Item]]) -> None:
        if not self.is_main or not val:
            return
        results = self.evaluate(val)
        log: dict[str, float] = {}
        for name, r in results.items():
            log.update(
                {
                    f"val/{name}/mpjpe": r.mpjpe,
                    f"val/{name}/pa_mpjpe": r.pa_mpjpe,
                    f"val/{name}/abs_mpjpe": r.abs_mpjpe,
                    f"val/{name}/pve": r.pve,
                    f"val/{name}/transl_err": r.transl_err_m,
                    f"val/{name}/map": r.map,
                    f"val/{name}/mean_iou": r.mean_iou,
                    f"val/{name}/float_m": r.float_m,
                    f"val/{name}/ground_abs_m": r.ground_abs_m,
                }
            )
            self._log(
                f"val {name}: n={r.n} mpjpe {r.mpjpe:.1f} "
                f"pa {r.pa_mpjpe:.1f} abs {r.abs_mpjpe:.1f} "
                f"transl {r.transl_err_m:.3f} m "
                f"mAP {r.map:.3f} float {r.float_m:.3f} m"
            )
        try:
            figures = eval_figures(
                self.model,
                {**val, **self.figure_loaders()},
                self.run_dir,
                self.step,
                self.device,
                smpl=self.smpl_eval,
                faces=None
                if self.model.smpl is None
                else np.asarray(self.model.smpl.faces, dtype=np.int64),
            )
        except Exception as exc:  # figures must never stop a run
            self._log(f"eval figures skipped: {exc}")
            figures = {}
        self._wandb_log({**log, **figures})
        (self.run_dir / f"val_{self.step:07d}.json").write_text(
            json.dumps({k: asdict(v) for k, v in results.items()}, indent=1)
        )
        # best.pt = lowest mean root-relative MPJPE over the validation
        # sources (box mAP is flat from the first evaluation with the point
        # anchor, so it no longer separates checkpoints)
        mpjpes = [r.mpjpe for r in results.values() if math.isfinite(r.mpjpe)]
        score = sum(mpjpes) / len(mpjpes) if mpjpes else math.inf
        if score < self.best:
            self.best = score
            self.save("best")
        # patience on pose: any source improving its best MPJPE counts
        improved = False
        for name, r in results.items():
            if r.mpjpe < self.best_mpjpe.get(name, math.inf):
                self.best_mpjpe[name] = r.mpjpe
                improved = True
        self.evals_since_improve = (
            0 if improved else self.evals_since_improve + 1
        )
        opt = self.cfg.optim
        if (
            opt.patience_evals > 0
            and self.step >= opt.min_steps
            and self.evals_since_improve >= opt.patience_evals
        ):
            self.early_stop = True
            self._log(
                f"early stop: no MPJPE improvement in the last "
                f"{self.evals_since_improve} evaluations (step {self.step})"
            )

    @property
    def epoch(self) -> float:
        """Passes over the training records so far."""
        return self.step / self.steps_per_epoch

    def _init_wandb(self) -> Any:
        if self.cfg.wandb_mode == "disabled":
            return None
        import wandb

        return wandb.init(
            entity=self.cfg.wandb_entity,
            project=self.cfg.wandb_project,
            name=self.run_name,
            id=self.run_name,
            resume="allow",
            mode=_wandb_mode(self.cfg.wandb_mode),
            config=to_dict(self.cfg),
            dir=str(self.run_dir),
        )

    def _wandb_log(self, values: dict[str, Any]) -> None:
        """Append to ``metrics.jsonl`` (mirrored to wandb from a node with
        internet, see ``lidar_bedlam/scripts/wandb_mirror.py``) and to
        wandb if live."""
        if not self.is_main:
            return
        row = {"step": self.step, "train/epoch": self.epoch, **values}
        with open(self.run_dir / "metrics.jsonl", "a") as fh:
            fh.write(json.dumps(row) + "\n")
        if self.wandb is not None:
            import wandb

            live = {
                k: wandb.Image(str(self.run_dir / v))
                if k.startswith("image/")
                else v
                for k, v in row.items()
            }
            self.wandb.log(live, step=self.step)


def _wandb_mode(mode: str) -> Literal["online", "offline", "disabled"]:
    if mode not in ("online", "offline", "disabled"):
        msg = f"unknown wandb mode {mode!r}"
        raise ValueError(msg)
    return mode  # type: ignore[return-value]


def new_run_name(root: Path, experiment: str) -> str:
    """``<experiment>-NNN`` with the next free number under ``root``."""
    existing = [p.name for p in root.glob(f"{experiment}-[0-9][0-9][0-9]")]
    nums = [int(n.rsplit("-", 1)[1]) for n in existing]
    return f"{experiment}-{(max(nums) + 1 if nums else 0):03d}"


def seed_everything(seed: int) -> None:
    """numpy + torch seeds."""
    np.random.seed(seed)
    torch.manual_seed(seed)
