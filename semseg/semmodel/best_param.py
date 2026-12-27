"""Class names, prompts and hyper-parameters for zero-shot scene segmentation.

The text tower must match the one the 2D backbone was aligned to:

    ScanNet   LSeg    512-d  ->  CLIP ViT-B/32
    nuScenes  OpenSeg 768-d  ->  CLIP ViT-L/14@336
"""

# --------------------------------------------------------------------------- #
#  ScanNet v2, 20 classes                                                      #
# --------------------------------------------------------------------------- #
SCANNET20 = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window',
    'bookshelf', 'picture', 'counter', 'desk', 'curtain', 'refrigerator',
    'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]

# --------------------------------------------------------------------------- #
#  nuScenes lidarseg, 16 classes                                               #
# --------------------------------------------------------------------------- #
NUSCENES16 = [
    'barrier', 'bicycle', 'bus', 'car', 'construction vehicle', 'motorcycle', 'person',
    'traffic cone', 'trailer', 'truck', 'drivable surface', 'other flat', 'sidewalk',
    'terrain', 'manmade', 'vegetation',
]

# Following OpenScene, nuScenes is classified against a 43-entry detailed vocabulary and the
# argmax is mapped back to the 16 evaluation classes.
NUSCENES_DETAILS = [
    'barrier', 'barricade', 'bicycle', 'bus', 'car', 'bulldozer', 'excavator', 'concrete mixer',
    'crane', 'dump truck', 'motorcycle', 'person', 'pedestrian', 'traffic cone', 'trailer',
    'semi trailer', 'cargo container', 'shipping container', 'freight container', 'truck',
    'road', 'curb', 'traffic island', 'traffic median', 'sidewalk', 'grass', 'grassland', 'lawn',
    'meadow', 'turf', 'sod', 'building', 'wall', 'pole', 'awning', 'tree', 'trunk', 'tree trunk',
    'bush', 'shrub', 'plant', 'flower', 'woods',
]
NUSCENES_DETAILS_MAP = [
    0, 0, 1, 2, 3, 4, 4, 4, 4, 4, 5, 6, 6, 7, 8, 8, 8, 8, 8, 9,
    10, 11, 11, 11, 12, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15,
]

CLASS_NAMES = {'scannet20': SCANNET20, 'nuscenes16': NUSCENES16}

# OpenScene renames ScanNet's last class before encoding (run/evaluate.py); nuScenes is used
# verbatim.
LABELSET = {
    'scannet20': SCANNET20[:-1] + ['other'],
    'nuscenes16': list(NUSCENES_DETAILS),
}

# argmax index -> eval class id.  None means the table is already in eval-class order.
LABEL_MAP = {'scannet20': None, 'nuscenes16': list(NUSCENES_DETAILS_MAP)}

best_prompt = {
    'scannet20': ['a {} in a scene'],
    'nuscenes16': ['a {} in a scene'],
}

text_encoder = {
    'scannet20': 'openai/clip-vit-base-patch32',     # LSeg  -> 512-d
    'nuscenes16': 'openai/clip-vit-large-patch14-336',  # OpenSeg -> 768-d (the @336 tower)
}

# See semgeozev2.HierMerge for `th_f`, `th_n` and `rounds`.
best_param = {
    'scannet20': dict(
        n_anchor=128,          # landmark queries per region for the consensus estimator
        q_gamma=1.0,           # sharpness of the structural confidence q_i
        th_f=0.85, th_n=0.30,  # merge admissibility
        rounds=10,             # hierarchy depth
        knn=8,                 # point neighbours used to build the region graph
        min_votes=4,           # multi-curve agreement needed to accept a neighbour pair
        curve_voxel=0.02, curve_max_dist=0.3,
        gamma0=0.0,            # inter-region residual strength (0 = off)
        w_c=1.0,               # colour cue is available
    ),
    'nuscenes16': dict(
        n_anchor=128,
        q_gamma=1.0,
        th_f=0.85, th_n=0.30,
        rounds=10,
        knn=8,
        min_votes=4,
        curve_voxel=0.20, curve_max_dist=3.0,   # outdoor scale
        gamma0=0.0,
        w_c=0.0,               # LiDAR has no colour
    ),
}
