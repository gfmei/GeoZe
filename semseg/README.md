# SemGeoZe v2: zero-shot 3D scene segmentation

Scene-level counterpart of [`partseg/`](../partseg/README.md). SemGeoZe v2 uses the geometry of the
point cloud, without trainable parameters, to refine per-point VLM features before matching them to
text. It supports **ScanNet v2** (LSeg features, 20 classes) and **nuScenes lidarseg** (OpenSeg
features, 16 classes, see [README_nuscenes.md](README_nuscenes.md)).

```
semseg/
  sem_run.py            entry point
  sem_prep.py           geometry cache for ScanNet (normals, FPFH, VCCS)
  scannet.py            ScanNet dataset
  nuscenes.py           nuScenes dataset
  metrics.py            mIoU / mAcc / OA
  bench_speed.py        inference-time benchmark
  bench_geoze.py        inference time of GeoZe on ScanNet scenes
  variance.py           bootstrap error bars
  probe_vocab.py        label-set and prompt comparison
  export_demo.py        scene export for the docs/ viewer
  semmodel/
    semgeozev2.py       model
    best_param.py       class names, prompts, hyper-parameters
    post_search.py      CLIP text table
    common.py           segment-reduction helpers
    vccs.py             Voxel Cloud Connectivity Segmentation
    curve.py            multi-curve voting kNN graph
```

## Usage

```bash
# once: per-scene normals + FPFH + VCCS (CPU, shardable)
python semseg/sem_prep.py --shard 0 --nshards 12

python semseg/sem_run.py                       # SemGeoZe v2, 312 validation scenes
python semseg/sem_run.py --baseline meanpool   # region mean pooling
python semseg/sem_run.py --baseline point      # per-point features
python semseg/sem_run.py --part vccs           # VCCS partition instead of mesh segments
python semseg/sem_run.py --curve               # multi-curve voting graph instead of a KD-tree

python semseg/bench_speed.py --dataset scannet # inference time
python semseg/variance.py --boot 2000          # bootstrap error bars
```

`--intra` and `--gamma0` enable the optional intra- and inter-region attention.

## Inference time

Aggregation only, one A100.

| dataset | points/scene | mean pooling | KD-tree graph | multi-curve voting |
|---|---|---|---|---|
| ScanNet | 166k | 1.60 ms | 113.75 ms | **81.89 ms** |
| nuScenes | 344k | 4.64 ms | 241.59 ms | **173.50 ms** |

## Results on ScanNet v2

Validation set, 312 scenes, fused LSeg features.

| | partition | mIoU | mAcc | OA |
|---|---|---|---|---|
| per-point argmax | - | 0.4972 | 0.6346 | 0.7598 |
| region mean pooling | mesh | 0.5564 | 0.6834 | **0.8147** |
| **SemGeoZe v2** | mesh | **0.5606** | **0.6856** | 0.8143 |
| SemGeoZe v2 `--curve` | mesh | 0.5585 | 0.6834 | 0.8137 |
| region mean pooling | vccs | 0.5229 | 0.6565 | 0.7916 |
| SemGeoZe v2 | vccs | 0.5236 | 0.6555 | 0.7941 |

- Bootstrapping the 312 scenes gives a difference of +0.0043 ± 0.0022 mIoU over region mean pooling
  with mesh segments (95% CI [−0.0001, +0.0087]).
- ScanNet was annotated on the mesh over-segmentation, so the mesh segments follow the label
  boundaries exactly. The VCCS partition does not use this information.

### Ablation

Difference in mIoU with respect to region mean pooling, mesh segments.

| stage | Δ mIoU | default |
|---|---|---|
| `HierMerge` | +0.0043 | on |
| `InterStructuralAttn` | +0.0015 | off |
| `IntraConsensusAttn` | +0.0002 | off |
