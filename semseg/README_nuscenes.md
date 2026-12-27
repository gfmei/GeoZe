# SemGeoZe v2 on nuScenes lidarseg

Outdoor LiDAR counterpart of the ScanNet pipeline ([README.md](README.md)), with the same model and
entry point.

## Data

OpenScene layout, index-aligned to the aggregated LiDAR scan:

```
<nusc_root>/val/<scene>.pth        tuple (coords [N,3] f64, 0, labels [N] f64, 255 = ignore)
<nusc_root>/val/<scene>_spt.npy    VCCS supervoxel ids [N] i32, 1024 per scan
<feat_root>/<scene>.pt             {"feat": [V,768] f16, "mask_full": [N] bool}
```

Set `NUSC_ROOT` and `FEAT_ROOT` in [`nuscenes.py`](nuscenes.py). The fused features are available for
the validation split only (6018 scans). No geometry cache is needed: normals are estimated on the GPU
from the neighbour graph, and the supervoxels are part of the data.

## Usage

```bash
python semseg/sem_run.py --dataset nuscenes                     # full validation set
python semseg/sem_run.py --dataset nuscenes --stride 20         # 301-scan subset
python semseg/sem_run.py --dataset nuscenes --baseline meanpool # region mean pooling
python semseg/sem_run.py --dataset nuscenes --baseline point    # per-point features
python semseg/sem_run.py --dataset nuscenes --th_f 0.98         # stricter merging

python semseg/bench_speed.py --dataset nuscenes                 # inference time
python semseg/probe_vocab.py                                    # label-set and prompt comparison
```

The CLIP text tower is downloaded from HuggingFace on first use.

## Results

301 validation scans (`--stride 20`), fused OpenSeg features.

| | mIoU | mAcc | OA |
|---|---|---|---|
| per-point argmax | 0.2882 | 0.4895 | 0.5079 |
| region mean pooling | **0.2995** | **0.5150** | 0.6102 |
| SemGeoZe v2, `th_f` 0.85 (default) | 0.2947 | 0.5045 | 0.6057 |
| SemGeoZe v2, `th_f` 0.98 | **0.2995** | 0.5136 | **0.6103** |

On nuScenes, SemGeoZe v2 is on par with region mean pooling at `th_f` 0.98 and slightly below it at
the default threshold.

## Inference time

Aggregation only, one A100.

| points/scan | mean pooling | KD-tree graph | multi-curve voting |
|---|---|---|---|
| 344k | 4.64 ms | 241.59 ms | **173.50 ms** |

## Text table

Following OpenScene, points are classified against a 43-entry detailed vocabulary and the argmax is
mapped back to the 16 evaluation classes. The text tower is CLIP ViT-L/14@336, which matches the
OpenSeg features. Region mean pooling on 31 scans, ViT-L/14 tower:

| text table | mIoU | OA |
|---|---|---|
| 16 evaluation names, `"{}"` | 0.1926 | 0.3826 |
| 16 evaluation names, `"a {} in a scene"` | 0.1843 | 0.3536 |
| 43 detailed names, `"{}"` | 0.2597 | 0.6068 |
| **43 detailed names, `"a {} in a scene"`** | **0.2691** | **0.6089** |

## Differences from the ScanNet configuration

| | ScanNet | nuScenes |
|---|---|---|
| colour | RGB per vertex | none (`w_c=0`) |
| normals | geometry cache | estimated from the kNN graph |
| `curve_voxel` / `curve_max_dist` | 0.02 m / 0.3 m | 0.20 m / 3.0 m |
| partition | mesh segments or VCCS | VCCS supervoxels |
