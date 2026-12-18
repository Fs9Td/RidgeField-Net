import numpy as np
import scipy.ndimage as ndi
import torch

from .ev_uav_metrics import EVUAVMetrics
from .losses import soft_skeletonize_3d


def rasterize(coords_xyz, grid_xyz, dilate_steps=0):
    x_size, y_size, t_size = [int(x) for x in grid_xyz]
    grid = np.zeros((t_size, y_size, x_size), dtype=np.uint8)
    if len(coords_xyz):
        c = np.clip(coords_xyz, 0.0, 1.0 - 1e-7)
        ix = np.minimum((c[:, 0] * x_size).astype(np.int64), x_size - 1)
        iy = np.minimum((c[:, 1] * y_size).astype(np.int64), y_size - 1)
        it = np.minimum((c[:, 2] * t_size).astype(np.int64), t_size - 1)
        grid[it, iy, ix] = 1
    if dilate_steps:
        grid = ndi.binary_dilation(grid, structure=np.ones((3, 3, 3), bool), iterations=int(dilate_steps)).astype(np.uint8)
    return grid


def structure_metrics(coords_xyz, pred, target, cfg):
    """Rasterize both volumes, then apply dilation and soft skeletonization.

    The default settings use one dilation step and ten skeletonization iterations.
    """
    grid_xyz = tuple(int(x) for x in cfg.eval.metric_grid)
    pred_grid = rasterize(coords_xyz[pred], grid_xyz, int(cfg.eval.metric_dilation_steps))
    gt_grid = rasterize(coords_xyz[target], grid_xyz, int(cfg.eval.metric_dilation_steps))
    pt = torch.from_numpy(pred_grid[None, None].astype(np.float32))
    gt = torch.from_numpy(gt_grid[None, None].astype(np.float32))
    with torch.no_grad():
        sp = soft_skeletonize_3d(pt, int(cfg.eval.cldice_skeleton_iterations))
        sg = soft_skeletonize_3d(gt, int(cfg.eval.cldice_skeleton_iterations))
        tprec = float((sp * gt).sum() / (sp.sum() + 1e-6))
        tsens = float((sg * pt).sum() / (sg.sum() + 1e-6))
        cldice = 2.0 * tprec * tsens / (tprec + tsens + 1e-6)
        pred_skel = (sp[0, 0].numpy() >= float(cfg.eval.binary_skeleton_threshold)).astype(np.uint8)
        gt_skel = (sg[0, 0].numpy() >= float(cfg.eval.binary_skeleton_threshold)).astype(np.uint8)
    conn = np.ones((3, 3, 3), dtype=np.uint8)  # 26-connectivity
    pred_labels, _ = ndi.label(pred_skel, structure=conn)
    gt_labels, gt_count = ndi.label(gt_skel, structure=conn)
    if gt_count == 0:
        frag = 0.0
    else:
        values = []
        for component in range(1, gt_count + 1):
            dilated = ndi.binary_dilation(gt_labels == component, structure=conn, iterations=1)
            ids = np.unique(pred_labels[dilated])
            n_parts = int((ids > 0).sum())
            values.append(max(n_parts - 1, 0))
        frag = float(np.mean(values))
    return float(cldice), float(frag)


class MetricAccumulator(EVUAVMetrics):
    def __init__(self, cfg):
        super().__init__(cfg.data.sensor_size, cfg.eval.pd_slice_ms, cfg.eval.threshold, cfg.eval.pd_eta)
        self.cfg = cfg
        self.structure_sums = np.zeros(2, dtype=np.float64)

    def update(self, probs, labels, coords_xyz, raw_coords, inst_ids):
        pred, gt = super().update(probs, labels, raw_coords, inst_ids)
        self.structure_sums += structure_metrics(coords_xyz, pred, gt, self.cfg)

    def merge_distributed(self, device):
        if torch.distributed.is_initialized():
            for values in (self.counts, self.structure_sums):
                tensor = torch.as_tensor(values, device=device)
                torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
                values[:] = tensor.cpu().numpy()

    def summary(self):
        scores = self.compute()
        tp, fp, fn = map(int, self.counts[2:5])
        cldice, frag = self.structure_sums / scores["samples"]
        scores.update(Dice=200.0 * tp / (2 * tp + fp + fn),
                      clDice=100.0 * float(cldice), Frag=float(frag))
        return scores
