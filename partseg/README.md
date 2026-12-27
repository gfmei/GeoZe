# SimpleGeoZe: zero-shot 3D part segmentation

Object-level counterpart of [`semseg/`](../semseg/README.md). SimpleGeoZe uses the geometry of the
shape, without trainable parameters, to refine per-point VLM features before matching them to text.

```
partseg/
  simple_geoze.py       SimpleGeoZe, entry point
  part_run.py           caches the multi-view CLIP features and runs GeoZe
  shapenet.py           ShapeNetPart dataset and cached-feature loader
  partclip/ rendering/  CLIP and the multi-view projection
  partmodel/
    partgeoze.py        GeoZe aggregation
    best_param.py       prompts and view weights
    post_search.py      text table and GeoZe evaluation
```

Point-graph primitives shared with `semseg/` are in [`common/pointops.py`](../common/pointops.py).

## Method

1. **Geometry-only partition**: k-means over position, normals and FPFH, followed by
   affinity-weighted boundary refinement with a concavity cue.
2. **Pooling**: masked mean of the unit VLM features inside each region.
3. **Classification**: region vectors are matched against the text table.
4. **Propagation**: each point takes the label of its region.

## Usage

```bash
# once per category: caches the CLIP features of ten rendered views under output/
python part_run.py --classchoice all --datasetpath YOUR_SHAPENET_PATH --extract_only

python simple_geoze.py --classchoice all         # SimpleGeoZe
python part_run.py --classchoice all             # GeoZe
```

`--n_sp` sets the number of superpoints, `--rounds` the boundary refinement rounds and `--knn` the
neighbourhood size.

## Results

ShapeNetPart test set, all 16 categories. Time covers the aggregation only (partition, pooling,
classification) on one A100 with batches of 15 shapes.

| | class-mIoU | instance-mIoU | ms/shape |
|---|---|---|---|
| per-point argmax | 50.53 | 51.59 | 0.03 |
| farthest-point Voronoi + pooling | 53.59 | 54.91 | 1.07 |
| **SimpleGeoZe** | 54.82 | 55.59 | **1.62** |
| GeoZe | **56.12** | **57.18** | 40.30 |

SimpleGeoZe is about 24x faster than GeoZe, with a class-mIoU 1.30 lower.

## Note on the cached features

`part_run.py` stores the feature maps channel-first, and `post_search.view_tokens` reads them with
the layout used when the released prompts and view weights were searched (`--layout repo`).
`--layout tokens` recovers the CLIP patch tokens, but it requires re-running the prompt search
(`--search`).
