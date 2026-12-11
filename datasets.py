# -*- coding: utf-8 -*-
"""
6 套裂缝数据集的扫描索引。

为什么不用数据集自带的 .lst：
  - 里面全是服务器绝对路径 /disk/gxy/...
  - GAPS384新/val.lst 指向的是 train_img（写错了）
所以这里直接扫目录建索引。

已处理的坑：
  1. CamCrack789 图叫 image-XX.png、标签叫 target-XX.png，文件名对不上，按数字序号配对
  2. 标签格式有 RGB / RGBA / L / 1-bit 四种，统一读成灰度再 >0 二值化
     （用 >0 而不是 >127，因为原训练代码 lib/datasets/crack.py 就是 label[label>0]=1）
  3. 目录名含中文（GAPS384新），读图必须走 engine.imread
"""
import os
import re

import cv2
import numpy as np

from engine import imread

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
# 少数数据集图片和标签文件名不同，靠数字序号配对
INDEX_PAIR_DATASETS = {"CamCrack789"}

_NUM = re.compile(r"(\d+)")


def _index_key(fname):
    m = _NUM.search(fname)
    return m.group(1) if m else None


def _stem_key(fname):
    return os.path.splitext(fname)[0]


def _pair_files(img_dir, lab_dir, by_index):
    """返回 [(图片路径, 标签路径)]，按文件名排序。"""
    if not (os.path.isdir(img_dir) and os.path.isdir(lab_dir)):
        return []
    imgs = sorted(f for f in os.listdir(img_dir)
                  if f.lower().endswith(IMG_EXT))
    labs = sorted(f for f in os.listdir(lab_dir)
                  if f.lower().endswith(IMG_EXT))
    key = _index_key if by_index else _stem_key
    lab_map = {}
    for f in labs:
        k = key(f)
        if k is not None:
            lab_map.setdefault(k, f)
    pairs = []
    for f in imgs:
        k = key(f)
        if k is not None and k in lab_map:
            pairs.append((os.path.join(img_dir, f),
                          os.path.join(lab_dir, lab_map[k])))
    return pairs


def load_label(path):
    """读标签并二值化成 0/1 的 uint8。"""
    lab = imread(path, cv2.IMREAD_GRAYSCALE)
    if lab is None:
        return None
    if lab.ndim == 3:
        lab = lab[:, :, 0]
    return (lab > 0).astype(np.uint8)


def load_image(path):
    return imread(path, cv2.IMREAD_COLOR)


class CrackDatasets:
    def __init__(self, root):
        self.root = root
        self.names = sorted(d for d in os.listdir(root)
                            if os.path.isdir(os.path.join(root, d)))
        self._cache = {}

    def splits(self, name):
        d = os.path.join(self.root, name)
        return [s for s in ("train", "val", "test")
                if os.path.isdir(os.path.join(d, s + "_img"))]

    def pairs(self, name, split):
        """返回该数据集某划分的 [(图, 标签)]，结果缓存。"""
        k = (name, split)
        if k not in self._cache:
            d = os.path.join(self.root, name)
            self._cache[k] = _pair_files(
                os.path.join(d, split + "_img"),
                os.path.join(d, split + "_lab"),
                by_index=name in INDEX_PAIR_DATASETS)
        return self._cache[k]

    def skeleton_path(self, name, split, img_path):
        """5 套数据集带骨架标注，可用于验证宽度估计。GAPS384新 没有。"""
        d = os.path.join(self.root, name, split + "_skeleton")
        if not os.path.isdir(d):
            return None
        stem = os.path.splitext(os.path.basename(img_path))[0]
        for ext in (".png", ".jpg"):
            p = os.path.join(d, stem + ext)
            if os.path.exists(p):
                return p
        return None

    def summary(self):
        out = []
        for name in self.names:
            row = {"name": name, "splits": {}}
            for s in self.splits(name):
                n = len(self.pairs(name, s))
                has_ske = os.path.isdir(
                    os.path.join(self.root, name, s + "_skeleton"))
                row["splits"][s] = {"count": n, "skeleton": has_ske}
            row["total"] = sum(v["count"] for v in row["splits"].values())
            out.append(row)
        return out
