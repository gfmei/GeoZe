"""nuScenes lidarseg loading for zero-shot semantic segmentation (mirrors semseg/scannet.py).

OpenScene layout, index-aligned to the aggregated LiDAR scan:

    <nusc_root>/val/<scene>.pth         tuple (coords [N,3] f64, 0, labels [N] f64, 255=ignore)
    <nusc_root>/val/<scene>_spt.npy     VCCS superpoint ids [N] i32 (1024 per scan)
    <feat_root>/<scene>.pt              {"feat": [V,768] f16, "mask_full": [N] bool}

The scans have no colour and no normals; normals are estimated from the neighbour graph (see
semmodel/common.estimate_normals). Features are OpenSeg (768-d).
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

NUSC_ROOT = '/leonardo_work/IscrC_ERAR/data/nuscenes/nuscenes_3d'
FEAT_ROOT = '/leonardo_work/IscrC_ERAR/data/nuscenes/nuscenes_multiview_openseg_val'

IGNORE = 255
NUM_CLASSES = 16


def scene_list(split='val', limit=0, stride=0, feat_root=FEAT_ROOT):
    """Scans that have fused features (the released split is val-only)."""
    names = sorted(f[:-3] for f in os.listdir(feat_root) if f.endswith('.pt'))
    if stride > 1:
        names = names[::stride]
    return names[:limit] if limit else names


class NuScenesSeg(Dataset):
    """__getitem__ -> dict(scene, xyz, rgb, normal, fpfh, feat, fmask, label, seg).

    `rgb`, `normal` and `fpfh` are None.
    """

    def __init__(self, split='val', part='spt', limit=0, stride=0,
                 nusc_root=NUSC_ROOT, feat_root=FEAT_ROOT):
        self.split, self.part = split, part
        self.nusc_root, self.feat_root = nusc_root, feat_root
        self.scenes = scene_list(split, limit, stride, feat_root)

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        scene = self.scenes[i]
        coord, _, label = torch.load(os.path.join(self.nusc_root, self.split, f'{scene}.pth'),
                                     map_location='cpu', weights_only=False)
        N = coord.shape[0]
        t = torch.load(os.path.join(self.feat_root, f'{scene}.pt'),
                       map_location='cpu', weights_only=False)
        fmask = np.asarray(t['mask_full']).astype(bool)
        feat = np.zeros((N, t['feat'].shape[1]), np.float32)
        feat[fmask] = t['feat'].float().numpy()
        seg = np.load(os.path.join(self.nusc_root, self.split, f'{scene}_spt.npy')).astype(np.int64)
        return {
            'scene': scene,
            'xyz': np.ascontiguousarray(coord.astype(np.float32)),
            'rgb': None,
            'normal': None,
            'fpfh': None,
            'feat': feat,
            'fmask': fmask,
            'label': label.astype(np.int64),
            'seg': np.unique(seg, return_inverse=True)[1].astype(np.int64),
        }
