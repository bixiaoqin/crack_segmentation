# -*- coding: utf-8 -*-
"""
评测指标与裂缝几何量。

像素级指标：IoU / F1 / Precision / Recall
边界指标：ODS / OIS（裂缝分割论文常用，需要在多个阈值上扫一遍）
几何量  ：面积占比、裂缝条数、骨架长度、平均/最大宽度

宽度估计沿用 crack_lib/Server.py 里 measure_crack_width 的思路：
距离变换 + Zhang-Suen 骨架化，取骨架上 2*距离 的均值。
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize


# ---------------------------------------------------------------- 像素指标
def pixel_metrics(pred, gt):
    """pred / gt 都是 0/1 的 uint8。"""
    p = pred.astype(bool)
    g = gt.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "iou": iou, "f1": f1,
            "precision": precision, "recall": recall}


def aggregate(per_image):
    """per_image 是 pixel_metrics 的列表。同时给 micro（按像素汇总）和 macro（按图平均）。"""
    if not per_image:
        return {}
    tp = sum(m["tp"] for m in per_image)
    fp = sum(m["fp"] for m in per_image)
    fn = sum(m["fn"] for m in per_image)
    micro_iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    micro_f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    micro_p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    micro_r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    return {
        "n": len(per_image),
        "micro_iou": micro_iou, "micro_f1": micro_f1,
        "micro_precision": micro_p, "micro_recall": micro_r,
        "macro_iou": float(np.mean([m["iou"] for m in per_image])),
        "macro_f1": float(np.mean([m["f1"] for m in per_image])),
        "macro_precision": float(np.mean([m["precision"] for m in per_image])),
        "macro_recall": float(np.mean([m["recall"] for m in per_image])),
    }


def ods_ois(probs, gts, thresholds=None):
    """
    ODS：所有图共用一个阈值时能取到的最高 F1
    OIS：每张图各取自己最优阈值时的 F1 平均
    probs/gts 必须是等长列表。
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.96, 0.05)
    best_f1_per_image = []
    curve = []
    for t in thresholds:
        f1s = []
        for prob, gt in zip(probs, gts):
            m = pixel_metrics((prob >= t).astype(np.uint8), gt)
            f1s.append(m["f1"])
        curve.append({"threshold": float(t), "f1": float(np.mean(f1s))})
        best_f1_per_image.append(f1s)
    arr = np.array(best_f1_per_image)          # [n_thresh, n_img]
    ois = float(arr.max(axis=0).mean())        # 每图取最优
    idx = int(arr.mean(axis=1).argmax())
    return {"ods": float(arr.mean(axis=1)[idx]),
            "ods_threshold": float(thresholds[idx]),
            "ois": ois,
            "curve": curve}


# ---------------------------------------------------------------- 几何量
def crack_geometry(mask, pixel_size=1.0):
    """mask 为 0/1 uint8。pixel_size 是每个像素对应的实际长度（默认 1 像素）。"""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    total = h * w
    area = int(m.sum())
    out = {
        "area_px": area,
        "area_ratio": area / total if total else 0.0,
        "count": 0,
        "skeleton_px": 0,
        "mean_width_px": 0.0,
        "max_width_px": 0.0,
    }
    if area == 0:
        return out

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out["count"] = int(n - 1)

    dt = cv2.distanceTransform(m, cv2.DIST_L2, 0)
    ske = skeletonize(m.astype(bool), method="zhang")
    out["skeleton_px"] = int(ske.sum())
    if out["skeleton_px"] > 0:
        widths = 2.0 * dt[ske]
        out["mean_width_px"] = float(widths.mean()) * pixel_size
        out["max_width_px"] = float(widths.max()) * pixel_size
    return out


def width_from_skeleton(skeleton_mask):
    """骨架标注本身是 1 像素细线，量它得到的是线的粗细而不是裂缝宽度，
    所以不要用它当"标注宽度"。保留这个函数只是为了说明为什么不能用。
    标注宽度请直接对标注掩膜调用 crack_geometry()。"""
    s = (skeleton_mask > 0).astype(np.uint8)
    if s.sum() == 0:
        return 0.0
    dt = cv2.distanceTransform(s, cv2.DIST_L2, 0)
    return float((2.0 * dt[s > 0]).mean())
