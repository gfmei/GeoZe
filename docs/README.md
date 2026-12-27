# Interactive scan viewer

**Live at [gfmei.github.io/GeoZe](https://gfmei.github.io/GeoZe/)**

A static WebGL2 viewer for precomputed SemGeoZe v2 results, without external dependencies.

```
docs/
  index.html            viewer
  scenes/manifest.json  list of scenes with their per-scene mIoU
  scenes/*.json         base64 typed arrays: xyz, rgb, gt, point, meanpool, semgeozev2, region
```

## Colour modes

| mode | description |
|---|---|
| **scan RGB** | the input scan |
| **ground truth** | ScanNet 20-class annotation |
| **per-point VLM** | classification of each point's fused LSeg feature |
| **region mean** | features averaged inside each segment, then classified |
| **SemGeoZe v2** | regions merged first, then pooled and classified |
| **merged regions** | the merged partition, coloured by region |
| **errors** | SemGeoZe v2 correct (green), wrong (red), unlabelled (grey) |

Drag to orbit, use the wheel to zoom, shift-drag to pan.

## Running locally

```bash
python -m http.server 8000 --directory docs
# then open http://localhost:8000
```

## Exporting scenes

```bash
python semseg/export_demo.py --candidates 40                 # writes scenes/*.json + manifest.json
python semseg/export_demo.py --candidates 40 --voxel 0.05    # smaller files
```

One scene is taken from each of the neutral, typical and good bands of the per-scene gain over region
mean pooling:

| scene | band | mIoU gain |
|---|---|---|
| `scene0606_01` | neutral | −0.0395 |
| `scene0207_00` | typical | −0.0031 |
| `scene0583_02` | good | +0.0215 |

`--voxel` sets the downsampling used for display. The reported mIoU is computed on the
full-resolution scan.
