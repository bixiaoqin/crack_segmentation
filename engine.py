# -*- coding: utf-8 -*-
"""
裂缝分割推理引擎

只做三件事：加载模型 -> 预处理 -> 滑窗推理。
不依赖原仓库的 yacs 配置和 mmcv，模型代码直接从 crack_segmentation_src 里按文件加载。

两个模型的差别（实测）：
  - 学生 MobileNetV3-UNet：输出是输入的 1/4，需要放大回原尺寸
  - 教师 DeepLabV3+     ：输出与输入同尺寸，不需要放大
"""
import importlib.util
import os
import sys
import types
from contextlib import contextmanager

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))

# ImageNet 归一化参数，与 lib/datasets/base_dataset.py 保持一致
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_config():
    import json
    with open(os.path.join(HERE, "config.json"), "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- 图像读写
def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread 不支持中文路径，改用 fromfile + imdecode。"""
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite(path, img):
    """同样规避中文路径写不进去的问题。"""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


# ---------------------------------------------------------------- 模型加载
def _patch_no_pretrain():
    """学生模型里写死了 mobilenet_v3_small(pretrained=True)，会联网下载 9.8MB。
    我们自己有权重，下载纯属浪费，必要时还会因为没网而卡死。
    这里把 pretrained=True 悄悄改成不加载预训练。"""
    import torchvision.models as tvm

    if getattr(tvm, "_crack_patched", False):
        return
    orig = tvm.mobilenet_v3_small

    def wrapper(*args, **kwargs):
        if kwargs.get("pretrained", False):
            kwargs["pretrained"] = False
            kwargs.setdefault("weights", None)
        return orig(*args, **kwargs)

    tvm.mobilenet_v3_small = wrapper
    tvm._crack_patched = True


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def _quiet():
    """lib/models/efficientnet.py 第 490 行会把整个网络结构 print 出来，
    构建教师模型时刷屏。这里临时把 stdout 丢掉，不改原仓库代码。"""
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        yield


def _build_student(src_root):
    _patch_no_pretrain()
    path = os.path.join(src_root, "lib", "models", "student_mobilenetv3_unet.py")
    mod = _load_module("crack_student", path)
    return mod.get_student(num_classes=2)


def _build_teacher(src_root):
    """教师模型的 seg_deeplabv3plus.py 用 `from models.xxx import ...`，
    需要先把 lib/models 伪装成一个叫 models 的包，否则导入会失败。"""
    models_dir = os.path.join(src_root, "lib", "models")
    with _quiet():
        if "models" not in sys.modules:
            pkg = types.ModuleType("models")
            pkg.__path__ = [models_dir]
            sys.modules["models"] = pkg
            for name in ["efficientnet_utils", "efficientnet", "mobilenetv2",
                         "_deeplab", "seg_deeplabv3plus"]:
                mod = _load_module("models." + name,
                                   os.path.join(models_dir, name + ".py"))
                setattr(pkg, name, mod)
        mod = sys.modules["models.seg_deeplabv3plus"]

        class _C:
            pass

        cfg = _C()
        cfg.DATASET = _C()
        cfg.DATASET.NUM_CLASSES = 2
        cfg.MODEL = _C()
        cfg.MODEL.EXTRA = _C()
        cfg.MODEL.EXTRA.BACKBONE = "efficientnet-b0"
        cfg.MODEL.EXTRA.PUBLIC_PRETRAIN = False   # 关掉，否则联网下 EfficientNet-B0
        return mod.get_seg_model(cfg)


def _load_weights(model, weights_path, strip_prefix):
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    if strip_prefix:
        n = len(strip_prefix)
        ckpt = {k[n:]: v for k, v in ckpt.items() if k.startswith(strip_prefix)}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    return len(missing), len(unexpected)


class CrackEngine:
    """按需加载并缓存模型，支持 student / teacher 随时切换。"""

    def __init__(self, config=None):
        self.cfg = config or load_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models = {}
        self.infer_cfg = self.cfg["inference"]

    # ---- 模型
    def available_models(self):
        return list(self.cfg["models"].keys())

    def get_model(self, key):
        if key in self.models:
            return self.models[key]
        if key not in self.cfg["models"]:
            raise KeyError("未知模型: %s" % key)

        spec = self.cfg["models"][key]
        src_root = self.cfg["source_root"]
        if spec["arch"] == "student_mobilenetv3_unet":
            model = _build_student(src_root)
        elif spec["arch"] == "seg_deeplabv3plus":
            model = _build_teacher(src_root)
        else:
            raise ValueError("不支持的架构: %s" % spec["arch"])

        missing, unexpected = _load_weights(
            model, spec["weights"], spec.get("strip_prefix", ""))
        model.eval()
        model.to(self.device)
        self.models[key] = {
            "net": model,
            "spec": spec,
            "missing": missing,
            "unexpected": unexpected,
            "params": sum(p.numel() for p in model.parameters()),
        }
        return self.models[key]

    # ---- 预处理
    @staticmethod
    def _normalize(img_bgr):
        x = img_bgr.astype(np.float32) / 255.0
        x = x[:, :, ::-1]                      # BGR -> RGB
        x = (x - MEAN) / STD
        x = x.transpose(2, 0, 1).copy()
        return torch.from_numpy(x).unsqueeze(0)

    @staticmethod
    def _pad_to(img, multiple=32):
        h, w = img.shape[:2]
        th = h if h % multiple == 0 else multiple * (h // multiple + 1)
        tw = w if w % multiple == 0 else multiple * (w // multiple + 1)
        if th == h and tw == w:
            return img
        return cv2.copyMakeBorder(img, 0, th - h, 0, tw - w,
                                  cv2.BORDER_CONSTANT, value=(255, 255, 255))

    # ---- 单块推理
    def _forward_prob(self, net, tile_bgr, out_stride):
        x = self._normalize(tile_bgr).to(self.device)
        with torch.no_grad():
            logits = net(x)
            prob = torch.softmax(logits, dim=1)[0, 1].cpu().numpy()
        th, tw = tile_bgr.shape[:2]
        if prob.shape != (th, tw):
            prob = cv2.resize(prob, (tw, th), interpolation=cv2.INTER_CUBIC)
        return np.clip(prob, 0.0, 1.0)

    # ---- 整图推理（滑窗 + 重叠融合）
    def predict_prob(self, img_bgr, model_key, tile_size=None, overlap=None):
        """返回与原图同尺寸的裂缝概率图 float32 [0,1]。"""
        entry = self.get_model(model_key)
        net, spec = entry["net"], entry["spec"]
        tile_size = tile_size or self.infer_cfg["tile_size"]
        overlap = overlap or self.infer_cfg["overlap"]

        h, w = img_bgr.shape[:2]
        stride = max(1, tile_size - overlap)

        # 小图：补齐到 32 倍数后整图一次推理
        if h <= tile_size and w <= tile_size:
            padded = self._pad_to(img_bgr)
            prob = self._forward_prob(net, padded, spec["output_stride"])
            return prob[:h, :w]

        # 大图：滑窗累加再平均
        acc = np.zeros((h, w), dtype=np.float32)
        cnt = np.zeros((h, w), dtype=np.float32)
        ys = list(range(0, max(1, h - tile_size + 1), stride))
        xs = list(range(0, max(1, w - tile_size + 1), stride))
        if ys[-1] != h - tile_size:
            ys.append(max(0, h - tile_size))
        if xs[-1] != w - tile_size:
            xs.append(max(0, w - tile_size))

        for y0 in ys:
            for x0 in xs:
                tile = img_bgr[y0:y0 + tile_size, x0:x0 + tile_size]
                tile = self._pad_to(tile)
                p = self._forward_prob(net, tile, spec["output_stride"])
                th = min(tile_size, h - y0)
                tw = min(tile_size, w - x0)
                acc[y0:y0 + th, x0:x0 + tw] += p[:th, :tw]
                cnt[y0:y0 + th, x0:x0 + tw] += 1.0

        cnt[cnt == 0] = 1.0
        return acc / cnt

    # ---- 概率 -> 掩膜
    def prob_to_mask(self, prob, threshold=None, min_area=None):
        threshold = self.infer_cfg["threshold"] if threshold is None else threshold
        min_area = self.infer_cfg["min_area"] if min_area is None else min_area
        mask = (prob >= threshold).astype(np.uint8)
        if min_area and min_area > 0:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            keep = np.zeros(n, dtype=bool)
            for i in range(1, n):
                keep[i] = stats[i, cv2.CC_STAT_AREA] >= min_area
            mask = keep[labels].astype(np.uint8)
        return mask

    def segment(self, img_bgr, model_key, threshold=None, min_area=None):
        """一步到位：原图 -> 概率图 -> 二值掩膜。"""
        prob = self.predict_prob(img_bgr, model_key)
        return prob, self.prob_to_mask(prob, threshold, min_area)


# ---------------------------------------------------------------- 可视化
def overlay(img_bgr, mask, color=(0, 0, 255), alpha=0.55):
    """把掩膜以半透明红色叠到原图上。"""
    out = img_bgr.copy()
    idx = mask > 0
    if idx.any():
        out[idx] = (out[idx] * (1 - alpha)
                    + np.array(color, dtype=np.float32) * alpha).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 255), 1)
    return out
