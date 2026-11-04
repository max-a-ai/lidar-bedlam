# LiDAR-HMR as the on-vehicle inference model

Goal (2026-11-04): fit the SMPL meshes of every pedestrian box of a frame
with LiDAR-HMR inside a 100 ms budget, on the car (RTX 4090) and on the
bicycle (Jetson Orin), with as many boxes per frame as possible.

## What was done

The release model (`third_party/LiDAR-HMR`, Waymo weights) needs its own
conda environment (torch 2.2, `pointops`, `torch_geometric`, `pytorch3d`
shim) and runs one person in 46 ms, eight in 101 ms on the 4090: 46 % of
the time is kernel-launch overhead (6,500 launches per forward), 18 ms is
a mesh-IK step that copies to the CPU in every one of its 23 joints, and
the attention cost grows with the 1,024 point tokens it repeats every
person to.

`lidar_bedlam/models/lidar_hmr/` is a pure-PyTorch port of the inference
path with the same weights (ported, not imported; the bundle is written
once from the conda environment by
`lidar_bedlam/scripts/baselines/export_lidar_hmr.py`):

| file | what |
|---|---|
| `ptv2.py` | Point Transformer V2 backbone in a padded `(B, M, ·)` layout: kNN by exact squared differences, grid pooling padded to a fixed capacity per stage, so every shape is static |
| `prn.py` | part segmentation + offset votes (vectorised soft vote), keypoint refinement transformer |
| `graphormer.py` | the 7-level graph-transformer cascade + mesh layer with dense adjacency (the sparse matmul of the original had no fp16 kernel) |
| `meshik.py` | the mesh IK with a Jacobi-based 3x3 Procrustes (cuSOLVER's SVD syncs and cannot be captured), joints grouped into 17 stages that keep the original's index-order semantics |
| `net.py` | `LidarHmr`, `load_lidar_hmr(bundle, n_points)` |
| `runner.py` | `FastLidarHmr`: batch buckets, one CUDA graph per bucket (shared memory pool), optional fp16 autocast, frame API |

Equivalence to the original on eight real Waymo clouds (fp32): mesh
vertices differ by at most 0.5 mm (512 points) / 2.2 mm (1,024 points),
0.03 / 0.11 mm on average; the remaining difference comes from the hard
vote threshold flipping on near-ties. `tests/test_lidar_hmr_port.py`
replays this check from the bundle.

## Accuracy (Waymo val, 894 persons, paper protocol)

| model | points | MPJPE | PA | abs | placement | mAP |
|---|---|---|---|---|---|---|
| original (conda) | 1024 | 84.7 | 62.9 | 114.1 | 8.1 cm | 0.484 |
| port, fp32 or fp16 | 1024 | 84.7 | 62.9 | 114.2 | 8.1 cm | 0.485 |
| original | 512 | 85.5 | 63.9 | 113.2 | 8.1 cm | 0.460 |
| port, fp32 | 512 | 85.6 | 63.9 | 113.3 | 8.1 cm | 0.460 |
| port, fp16 | 512 | 85.6 | 63.9 | 113.3 | 8.1 cm | 0.460 |
| original | 256 | 90.6 | 67.7 | 117.7 | 8.4 cm | 0.426 |
| original | 128 | 105.0 | 78.6 | 134.2 | 9.4 cm | 0.389 |

512 points per person is the deployment default (+0.8 mm for a quarter
of the attention cost); fp16 costs nothing measurable.
(`outputs/baselines/results_lidarhmr_fast.json`,
`results_lidarhmr_npoints.json`.)

## Latency on the RTX 4090 (wall ms per frame, median of 20)

Input copy and output copy included; `B` = pedestrians per frame.

| variant | B=1 | 2 | 4 | 8 | 16 | 32 | 48 | 64 | fits in 100 ms |
|---|---|---|---|---|---|---|---|---|---|
| original, 1024 pts, fp32 | 45.9 | 52.7 | 68.2 | 101.4 | 168.4 | 308.5 | - | 583.5 | 7 |
| port eager fp32, 512 | 37.6 | 38.0 | 38.5 | 39.8 | 52.6 | 79.8 | 108.5 | 138.0 | 32 |
| port graph fp32, 512 | 11.6 | 14.0 | 16.9 | 22.8 | 36.8 | 65.2 | 95.4 | 125.8 | 48 |
| **port graph fp16, 512** | **10.1** | 10.9 | 12.1 | 14.0 | 18.4 | 28.7 | 40.5 | **52.4** | **64 (120 in two chunks)** |
| port graph fp16, 1024 | 10.5 | - | - | 16.6 | 25.4 | 44.5 | 64.5 | 84.8 | 64 |

Where the time goes (graph, fp16, 512 points): the mesh IK is a fixed
5 ms (17 sequential stages), the point backbone 2 ms at B=1 and 11 ms at
B=32, the graphormer cascade 2 and 9 ms. A frame with more persons than
the largest bucket (64) runs in chunks of 64.
(`outputs/baselines/lidar-hmr-fast-bench-n{512,1024}.json`.)

## Jetson Orin

Not measured here (no device on this network). The port has no custom
kernels and no dependency beyond PyTorch and NumPy, so it runs on the
JetPack 6 PyTorch wheels unchanged; CUDA graphs and fp16 autocast are
supported on Orin. To get the numbers, copy the bundle and run

```bash
uv run python lidar_bedlam/scripts/baselines/run_lidar_hmr_fast.py \
    bench --n-points 512 --half --batches 1,2,4,8,16,32 --budget-ms 100 \
    --json outputs/baselines/lidar-hmr-fast-bench-orin.json
```

Expectation, not a measurement: the compute-bound part scales with the
fp16 throughput ratio (~5-8x slower than the 4090), the graph-launch floor
much less, so the 8-16 bucket should fit the budget at 512 points. If it
does not: `--n-points 256` (−6 mm MPJPE, about half the backbone and
attention cost), keep buckets at or below 32 (the shared graph pool at
512 points and buckets up to 64 holds ~8 GB; an Orin NX has 16 GB in all).
A further step would be INT8 / TensorRT through `torch.export`, which the
static shapes now allow; the Jacobi IK would stay in PyTorch.

## Using it

```python
from pathlib import Path
from lidar_bedlam.models.lidar_hmr.runner import FastLidarHmr

runner = FastLidarHmr(
    bundle=Path("resources/pretrained-checkpoints/lidar-hmr/lidar_hmr_port.pt"),
    n_points=512, half=True,
)
runner.warm_up()  # captures the graphs (seconds); otherwise lazily per bucket
# clouds: one (n_i, 3) float array per pedestrian box, z up, metres, in the
# sensor frame; roots: the (P, 3) box centres (default: extent centres)
frame = runner.predict(clouds, roots=box_centres)
frame.vertices   # (P, 6890, 3) in the input frame
frame.theta      # (P, 72) SMPL pose, axis-angle, root first
frame.betas      # (P, 10)
frame.joints15   # (P, 15, 3) the keypoints the PRN voted
frame.seconds    # wall time of the model call
```

The model frame is z up with the body centred on the root, exactly the
original's recipe (`run_lidar_hmr.py` shows the OpenCV-camera conversion);
clouds with fewer than `n_points` returns are repeated, larger ones
subsampled with the runner's generator.

## Files

- bundle: `resources/pretrained-checkpoints/lidar-hmr/lidar_hmr_port.pt`
  (203 MB, not in git; regenerate with the export script in the
  `lidar-hmr` conda environment, source md5 recorded in its `meta`)
- predictions used above: `outputs/baselines/lidar-hmr-fast-n{512,512-fp16,1024}/`
- scoring: `lidar_bedlam/scripts/score_baselines.py --config configs/m_boxhead_v3.yaml`
