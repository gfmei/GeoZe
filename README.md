# Geometrically-driven Aggregation for Zero-shot 3D Point Cloud Understanding

Official implementation of [Geometrically-driven Aggregation for Zero-shot 3D Point Cloud Understanding (GeoZe)](https://arxiv.org/abs/2312.02244).

[Guofeng Mei](https://gfmei.github.io/),  [Luigi Riz](https://scholar.google.com/citations?user=djO2pVUAAAAJ), 
[Yiming Wang](https://scholar.google.com/citations?user=KBZ3zrEAAAAJ), 
[Fabio Poiesi](https://scholar.google.com/citations?user=BQ7li6AAAAAJ)

Technologies of Vision (TeV), Foundation Bruno Kessler &nbsp; &nbsp;

{gmei, luriz, ywang, poiesi}@fbk.eu

**CVPR 2024**
[Project Page](https://luigiriz.github.io/geoze-website/) | [Arxiv Paper](https://arxiv.org/abs/2312.02244) | [**Live Demo**](https://gfmei.github.io/GeoZe/)

## Demos

**[Interactive scan viewer](https://gfmei.github.io/GeoZe/)** ([source](docs/README.md)): compare the
raw scan, the ground truth, per-point VLM predictions, region mean pooling and SemGeoZe v2 on ScanNet
scenes.

**HuggingFace Space** ([source](demo/README.md)): run the aggregation on CPU and adjust the merge
thresholds interactively.

```bash
pip install -r demo/requirements.txt
python demo/pack_space.py
python demo/pack_space_data.py --scenes scene0207_00 scene0583_02 scene0606_01 --voxel 0.06
cd demo && python app.py                         # http://127.0.0.1:7860
```

## News
* We release **SimpleGeoZe**, the object-level pipeline for zero-shot part segmentation — **~24x faster** than GeoZe on ShapeNetPart 🔥.
* We release **SemGeoZe v2**, the scene-level pipeline for zero-shot semantic segmentation — **~26x faster** than GeoZe on ScanNet 🔥.
* We release the code for zero-shot 3D part segmentation 🔥.
* Our paper has been accepted by CVPR 2024 🔥.


## Introduction
We introduce the first training-free aggregation technique that leverages the point cloud’s 3D geometric structure to improve 
the quality of the transferred VLM representations. 

<img src="assets/pipline.png" style="zoom: 120%;">

Our approach first clusters point cloud ${\mathcal{P}}$ into superpoints $\bar{{\mathcal{P}}}$ along with their 
associated geometric representation $\bar{{\mathcal{G}}}$, VLM representation $\bar{{\mathcal{F}}}$, and anchors ${{\mathcal{C}}}$. 
For each superpoint $\bar{{p}_j}$, we identify its $knn$ within the point cloud to form a patch ${\mathcal{P}}^j$ with their features ${\mathcal{G}}^j$ and ${\mathcal{F}}^j$.
For each patch, we perform a local feature aggregation to refine the VLM representations ${{\mathcal{F}}}$.
The superpoints then undergo a process of global aggregation. 
A global-to-local aggregation process is applied to update the per-point features.
Lastly, we employ the VLM feature anchors to further refine per-point features, which are then ready to be utilized for 
downstream tasks.

## SemGeoZe v2: scene semantic segmentation

`semseg/` extends the aggregation to scenes, on **ScanNet v2** (LSeg features, 20 classes) and
**nuScenes lidarseg** (OpenSeg features, 16 classes).

Instead of attending within patches, SemGeoZe v2 merges the regions of a geometric partition. Adjacent
regions merge in mutual-best-match pairs when they agree both semantically
($\cos(z_m,z_n)\ge\theta_f$) and geometrically (mean normal agreement and boundary gate
$b_{mn}\ge\theta_n$, computed on the point pairs that straddle the two regions). The neighbour graph
is built by multi-curve voting: eight space-filling curves ({z, z-trans, Hilbert, Hilbert-trans} x
{origin, half-cell shift}) each propose neighbour pairs, and a pair is kept only when several curves
agree. This runs in $O(N\log N)$ on the GPU without a KD-tree.

### Inference time

Aggregation only, one A100, 166k points/scene, mean over 57 ScanNet scenes:

| method | time/scene | speed-up |
|---|---|---|
| OpenScene (paper, Table 6) | 2088.72 ms | - |
| GeoZe (paper, Table 6) | 2125.61 ms | 1.0x |
| **SemGeoZe v2**, KD-tree graph | 113.75 ms | 18.7x |
| **SemGeoZe v2**, multi-curve voting graph | **81.89 ms** | **25.9x** |

The OpenScene and GeoZe times are quoted from the paper and were measured on different hardware.
`semseg/bench_geoze.py` times GeoZe's object-level configuration on the same A100: 380.00 ms for a
scene subsampled to 40,000 points with 128 superpoints.

### Results

**ScanNet v2 val**, 312 scenes, LSeg features, mesh segments ([details](semseg/README.md)):

| | mIoU | mAcc | OA |
|---|---|---|---|
| per-point argmax | 0.4972 | 0.6346 | 0.7598 |
| region mean pooling | 0.5564 | 0.6834 | **0.8147** |
| **SemGeoZe v2** | **0.5606** | **0.6856** | 0.8143 |

Bootstrapping the scenes gives a difference of +0.0043 ± 0.0022 mIoU over region mean pooling (95% CI
[−0.0001, +0.0087]). ScanNet was annotated on these mesh segments; results with a VCCS partition are
in [`semseg/README.md`](semseg/README.md).

**nuScenes lidarseg val**, 301 scans, OpenSeg features, VCCS supervoxels
([details](semseg/README_nuscenes.md)):

| | mIoU | mAcc | OA |
|---|---|---|---|
| per-point argmax | 0.2882 | 0.4895 | 0.5079 |
| region mean pooling | **0.2995** | **0.5150** | 0.6102 |
| SemGeoZe v2 (`th_f` 0.98) | **0.2995** | 0.5136 | **0.6103** |

## SimpleGeoZe: part segmentation

[`partseg/simple_geoze.py`](partseg/simple_geoze.py) replaces the per-superpoint attention of GeoZe
with a geometry-only partition, mean pooling inside each region, and a classification of the region
vectors whose label is propagated to the points ([details](partseg/README.md)).

ShapeNetPart test set, all 16 categories, aggregation only on one A100:

| | class-mIoU | instance-mIoU | ms/shape |
|---|---|---|---|
| per-point argmax | 50.53 | 51.59 | 0.03 |
| farthest-point Voronoi + pooling | 53.59 | 54.91 | 1.07 |
| **SimpleGeoZe** | 54.82 | 55.59 | **1.62** |
| GeoZe | **56.12** | **57.18** | 40.30 |

SimpleGeoZe is about 24x faster than GeoZe, with a class-mIoU 1.30 lower.

## Usage

### Installation

Part segmentation:

```bash
conda install pytorch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 pytorch-cuda=11.8 -c pytorch -c nvidia
pip install open-clip-torch==2.24.0
pip install open3d natsort matplotlib tqdm opencv-python scipy plyfile
```

Scene segmentation (`open3d` is only needed for the ScanNet geometry cache):

```bash
pip install transformers scipy open3d
```

The text tables are cached under `semseg/cache/`. To rebuild them:

```bash
python -c "from semseg.semmodel.post_search import search_prompt; \
           [search_prompt(d, only_evaluate=False) for d in ('scannet20','nuscenes16')]"
```

### Evaluation
 Part segmentation — **ShapeNetPart** ([docs](partseg/README.md))

```bash
cd partseg
# once per category: caches the CLIP pass over ten rendered views under output/
python part_run.py --classchoice all --datasetpath Your_shapenet_path --extract_only

python simple_geoze.py --classchoice all     # SimpleGeoZe
python part_run.py --classchoice all         # GeoZe
```

 Semantic segmentation — **ScanNet v2** ([docs](semseg/README.md))

```bash
# one-off geometry cache (normals + FPFH + VCCS), CPU, shardable
python semseg/sem_prep.py --shard 0 --nshards 12

python semseg/sem_run.py                           # SemGeoZe v2 on the val split
python semseg/sem_run.py --baseline meanpool       # region mean pooling
python semseg/sem_run.py --curve                   # multi-curve voting graph (fastest)
python semseg/sem_run.py --part vccs               # VCCS partition, no mesh segments
```

 Semantic segmentation — **nuScenes lidarseg** ([docs](semseg/README_nuscenes.md))

```bash
python semseg/sem_run.py --dataset nuscenes
python semseg/sem_run.py --dataset nuscenes --stride 20            # 301-scan subset
python semseg/sem_run.py --dataset nuscenes --baseline meanpool
```

 Benchmarks

```bash
python semseg/bench_speed.py --dataset scannet     # inference time
python semseg/probe_vocab.py                       # nuScenes label-set and prompt comparison
```

Dataset paths default to the OpenScene layout and are set at the top of
[`semseg/scannet.py`](semseg/scannet.py) and [`semseg/nuscenes.py`](semseg/nuscenes.py):

```
scannet_3d/{train,val}/<scene>_vh_clean_2.pth      coords, colours, labels
scannet_lseg_teacher/<scene>.pth                   fused LSeg features (512-d)
nuscenes_3d/val/<scene>.pth  + <scene>_spt.npy     coords, labels, VCCS supervoxels
nuscenes_multiview_openseg_val/<scene>.pt          fused OpenSeg features (768-d)
```

## TODO
- [x] Provide code for part segmentation ([SimpleGeoZe](partseg/README.md))
- [x] Provide code for scene semantic segmentation ([ScanNet](semseg/README.md), [nuScenes](semseg/README_nuscenes.md))
- [x] Support in-website demo (GitHub Pages viewer + HuggingFace Space)

We are very much welcome all kinds of contributions to the project.

## Contributors

The original GeoZe (CVPR 2024) is by Guofeng Mei, Luigi Riz, Yiming Wang and Fabio Poiesi.

**SemGeoZe v2** (`semseg/`, `docs/`, `demo/`) was designed by
[Guofeng Mei](https://gfmei.github.io/): the VCCS-guided parameter-free aggregation for scenes,
the space-filling-curve serialization that replaces the KD-tree, and the multi-curve voting
neighbour graph that makes it both cheaper and more accurate than exact kNN.

**SimpleGeoZe** (`partseg/simple_geoze.py`) carries the same design to objects: geometry-only
superpoints with a concavity cue, a region pool, and a classification of the region vectors whose
label is propagated to points.

## Citation
If you find our code or paper useful, please cite
```bibtex
@inproceedings{mei2024geometrically,
  title     = {Geometrically-driven Aggregation for Zero-shot 3D Point Cloud Understanding},
  author    = {Mei, Guofeng and Riz, Luigi and Wang, Yiming and Poiesi, Fabio},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2024}
```

## Acknowledgement

This repo benefits from [PointCLIPV2](https://github.com/yangyangyang127/PointCLIP_V2), [CLIP](https://github.com/openai/CLIP), 
and [OpenScene](https://github.com/pengsongyou/openscene). Thanks for their wonderful works.