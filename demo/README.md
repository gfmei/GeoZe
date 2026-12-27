---
title: SemGeoZe v2
emoji: 🧊
colorFrom: gray
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
---

# SemGeoZe v2: training-free 3D scene segmentation

Interactive demo for the scene-level extension of
[GeoZe (CVPR 2024)](https://arxiv.org/abs/2312.02244). A static viewer is available at
[gfmei.github.io/GeoZe](https://gfmei.github.io/GeoZe/).

The 2D feature fusion is precomputed in `data/*.npz`; the geometric aggregation runs on each request.

## Controls

| control | description |
|---|---|
| `th_f` | semantic merge threshold: minimum feature cosine between two adjacent regions |
| `th_n` | geometric merge threshold: minimum normal agreement and boundary gate |
| `rounds` | depth of the merging hierarchy |
| view | `SemGeoZe v2` / `region mean pooling` / `ground truth` / `merged regions` |

With `th_f = 1.00` no regions merge and the output equals region mean pooling. Lower values merge more
regions; the default is 0.85. Results on the full validation set are in
[`semseg/README.md`](https://github.com/gfmei/GeoZe/blob/master/semseg/README.md).

## Running locally

```bash
pip install -r demo/requirements.txt
python demo/pack_space.py          # builds semgeozev2.py + serialization/
python demo/pack_space_data.py --scenes scene0207_00 scene0583_02 scene0606_01 --voxel 0.06
cd demo && python app.py           # http://127.0.0.1:7860
```

`pack_space_data.py` needs the ScanNet data and the `semseg/` package. `semgeozev2.py` and
`serialization/` are generated from `semseg/` and `libs/serialization/`, so re-run `pack_space.py`
after editing either.

## Deploying to a Space

```bash
pip install huggingface_hub && huggingface-cli login

huggingface-cli repo create semgeoze-v2 --type space --space_sdk gradio
git clone https://huggingface.co/spaces/<user>/semgeoze-v2 && cd semgeoze-v2

python ../demo/pack_space.py                  # regenerates semgeozev2.py + serialization/
cp ../demo/{app.py,semgeozev2.py,requirements.txt,README.md} .
cp -r ../demo/serialization ../demo/data .

git lfs install && git lfs track "data/*.npz"
git add -A && git commit -m "SemGeoZe v2 demo" && git push
```

`data/` is about 62 MB, so run `git lfs track` before the first `git add`. Set `GEOZE_DATA` to load the
scenes from another directory.

## Adding scenes

```bash
python demo/pack_space_data.py --scenes scene0011_00 scene0025_00 --voxel 0.06
```

`--voxel` sets the downsampling. The displayed mIoU is computed on the downsampled points, so it differs
slightly from the full-resolution results.
