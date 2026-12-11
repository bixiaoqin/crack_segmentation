# -*- coding: utf-8 -*-
"""
裂缝分割演示系统 · Flask 后端

接口：
  GET  /                      首页
  GET  /api/models            模型列表（教师 / 学生）
  GET  /api/datasets          6 套数据集的规模统计
  GET  /api/sample_image      取某数据集某张原图（用于页面直接试用）
  POST /api/predict           单图分割（上传文件 或 指定数据集样本）
  POST /api/evaluate          数据集评测（后台任务）
  POST /api/compare           教师 vs 学生 对比（后台任务）
  GET  /api/task/<task_id>    查询任务进度与结果
  GET  /files/<path>          读取 uploads / results 下的图片

存储：uploads/ 存原图，results/ 存结果图，records.json 存检测记录。
第一版不上数据库，元数据用 JSON 足够。
"""
import io
import json
import os
import random
import threading
import time
import uuid

import cv2
import numpy as np
from flask import Flask, abort, jsonify, render_template, request, send_file

import datasets as ds_mod
import metrics as mt
from engine import CrackEngine, imwrite, load_config, overlay

HERE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(HERE, "uploads")
RESULT_DIR = os.path.join(HERE, "results")
RECORDS = os.path.join(HERE, "records.json")
for d in (UPLOAD_DIR, RESULT_DIR):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024   # 单图最大 64MB

CFG = load_config()
ENGINE = CrackEngine(CFG)
DATASETS = ds_mod.CrackDatasets(CFG["dataset_root"])

TASKS = {}
TASKS_LOCK = threading.Lock()


# ---------------------------------------------------------------- 工具
def _save_records(rec):
    data = []
    if os.path.exists(RECORDS):
        try:
            with open(RECORDS, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            data = []
    data.insert(0, rec)
    data = data[:500]
    with open(RECORDS, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _encode_png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else None


def _safe_key(key):
    if key not in CFG["models"]:
        abort(400, "未知模型: %s" % key)
    return key


def _parse_float(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _parse_int(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- 页面与元信息
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/models")
def api_models():
    out = []
    for key, spec in CFG["models"].items():
        item = {
            "key": key,
            "label": spec["label"],
            "desc": spec["desc"],
            "weights_exists": os.path.exists(spec["weights"]),
        }
        try:
            entry = ENGINE.get_model(key)
            item["params"] = entry["params"]
            item["missing_keys"] = entry["missing"]
            item["unexpected_keys"] = entry["unexpected"]
            item["loaded"] = True
        except Exception as e:                       # 权重缺失等异常不阻塞页面
            item["loaded"] = False
            item["error"] = "%s: %s" % (type(e).__name__, e)
        out.append(item)
    return jsonify({"models": out, "device": str(ENGINE.device),
                    "defaults": CFG["inference"]})


@app.route("/api/datasets")
def api_datasets():
    return jsonify({"root": CFG["dataset_root"],
                    "datasets": DATASETS.summary()})


@app.route("/api/sample_image")
def api_sample_image():
    name = request.args.get("dataset")
    split = request.args.get("split", "test")
    idx = _parse_int(request.args.get("index"), 0)
    pairs = DATASETS.pairs(name, split)
    if not pairs:
        abort(404, "该数据集划分没有样本")
    idx = max(0, min(idx, len(pairs) - 1))
    img_path = pairs[idx][0]
    img = ds_mod.load_image(img_path)
    if img is None:
        abort(500, "读取失败: %s" % img_path)
    data = _encode_png(img)
    return send_file(io.BytesIO(data), mimetype="image/png",
                     download_name=os.path.basename(img_path))


# ---------------------------------------------------------------- 单图分割
@app.route("/api/predict", methods=["POST"])
def api_predict():
    model_key = _safe_key(request.form.get("model", "student"))
    threshold = _parse_float(request.form.get("threshold"),
                             CFG["inference"]["threshold"])
    min_area = _parse_int(request.form.get("min_area"),
                          CFG["inference"]["min_area"])

    gt_path = None      # 数据集样本才有标注
    ds_name = request.form.get("dataset")
    ds_split = request.form.get("split", "test")

    # 两种输入：上传文件 / 数据集样本
    if "file" in request.files and request.files["file"].filename:
        f = request.files["file"]
        buf = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            abort(400, "无法解析上传的图片")
        src_name = f.filename
        src_path = os.path.join(UPLOAD_DIR, "%s_%s" % (
            uuid.uuid4().hex[:8], os.path.basename(f.filename)))
        imwrite(src_path, img)
    else:
        idx = _parse_int(request.form.get("index"), 0)
        pairs = DATASETS.pairs(ds_name, ds_split)
        if not pairs:
            abort(404, "该数据集划分没有样本")
        idx = max(0, min(idx, len(pairs) - 1))
        img_path, gt_path = pairs[idx]
        img = ds_mod.load_image(img_path)
        if img is None:
            abort(500, "读取失败: %s" % img_path)
        src_name = os.path.basename(img_path)
        src_path = img_path

    h, w = img.shape[:2]
    t0 = time.time()
    prob, mask = ENGINE.segment(img, model_key, threshold, min_area)
    elapsed = time.time() - t0

    geo = mt.crack_geometry(mask)
    ov = overlay(img, mask)

    stem = uuid.uuid4().hex[:10]
    mask_name = "%s_mask.png" % stem
    ov_name = "%s_overlay.png" % stem
    imwrite(os.path.join(RESULT_DIR, mask_name), mask * 255)
    imwrite(os.path.join(RESULT_DIR, ov_name), ov)

    # 如果是数据集样本且有标注，顺带算精度
    eval_info = None
    if gt_path and os.path.exists(gt_path):
        gt = ds_mod.load_label(gt_path)
        if gt is not None and gt.shape == mask.shape:
            eval_info = mt.pixel_metrics(mask, gt)
            gt_geo = mt.crack_geometry(gt)
            eval_info["gt_area_ratio"] = gt_geo["area_ratio"]
            eval_info["gt_count"] = gt_geo["count"]
            # 标注宽度必须用标注掩膜算，不能用骨架标注：
            # 骨架本身是 1 像素细线，量出来恒为 2，和裂缝宽度没有可比性
            eval_info["gt_mean_width_px"] = gt_geo["mean_width_px"]
            eval_info["gt_skeleton_px"] = gt_geo["skeleton_px"]

    rec = {
        "id": stem,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": src_name,
        "model": model_key,
        "threshold": threshold,
        "size": [w, h],
        "elapsed_ms": round(elapsed * 1000, 1),
        "area_ratio": round(geo["area_ratio"], 5),
        "count": geo["count"],
        "mean_width_px": round(geo["mean_width_px"], 2),
    }
    _save_records(rec)

    return jsonify({
        "ok": True,
        "record": rec,
        "geometry": geo,
        "eval": eval_info,
        "mask_url": "/files/results/%s" % mask_name,
        "overlay_url": "/files/results/%s" % ov_name,
    })


@app.route("/api/records")
def api_records():
    if not os.path.exists(RECORDS):
        return jsonify({"records": []})
    with open(RECORDS, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except Exception:
            data = []
    return jsonify({"records": data[:100]})


# ---------------------------------------------------------------- 后台任务
def _new_task(kind, meta):
    tid = uuid.uuid4().hex[:12]
    with TASKS_LOCK:
        TASKS[tid] = {"id": tid, "kind": kind, "status": "running",
                      "progress": 0, "total": 0, "message": "准备中",
                      "meta": meta, "result": None, "error": None,
                      "started": time.time()}
    return tid


def _update(tid, **kw):
    with TASKS_LOCK:
        if tid in TASKS:
            TASKS[tid].update(kw)


def _run_eval(tid, dataset, split, model_key, limit, threshold, min_area,
              with_ods):
    try:
        pairs = DATASETS.pairs(dataset, split)
        if not pairs:
            raise ValueError("该数据集划分没有样本")
        if limit and limit < len(pairs):
            rnd = random.Random(0)
            pairs = rnd.sample(pairs, limit)
        _update(tid, total=len(pairs), message="推理中")

        per_image, probs, gts, times = [], [], [], []
        for i, (ip, lp) in enumerate(pairs):
            img = ds_mod.load_image(ip)
            gt = ds_mod.load_label(lp)
            if img is None or gt is None or gt.shape != img.shape[:2]:
                _update(tid, progress=i + 1)
                continue
            t0 = time.time()
            prob, mask = ENGINE.segment(img, model_key, threshold, min_area)
            times.append(time.time() - t0)
            per_image.append(mt.pixel_metrics(mask, gt))
            if with_ods:
                probs.append(prob)
                gts.append(gt)
            _update(tid, progress=i + 1,
                    message="推理中 %d/%d" % (i + 1, len(pairs)))

        agg = mt.aggregate(per_image)
        result = {"dataset": dataset, "split": split, "model": model_key,
                  "threshold": threshold, "min_area": min_area,
                  "metrics": agg,
                  "avg_ms": round(float(np.mean(times)) * 1000, 1)
                  if times else 0.0,
                  "total_ms": round(float(np.sum(times)) * 1000, 1)
                  if times else 0.0}
        if with_ods and probs:
            _update(tid, message="计算 ODS/OIS（多阈值扫描）")
            result["boundary"] = mt.ods_ois(probs, gts)
        _update(tid, status="done", result=result, message="完成")
    except Exception as e:
        _update(tid, status="failed", error="%s: %s" % (type(e).__name__, e),
                message="失败")


def _run_compare(tid, dataset, split, limit, threshold, min_area):
    try:
        pairs = DATASETS.pairs(dataset, split)
        if not pairs:
            raise ValueError("该数据集划分没有样本")
        if limit and limit < len(pairs):
            pairs = random.Random(0).sample(pairs, limit)

        keys = list(CFG["models"].keys())
        stats = {k: {"per": [], "times": []} for k in keys}
        _update(tid, total=len(pairs) * len(keys), message="对比推理中")

        done = 0
        for ip, lp in pairs:
            img = ds_mod.load_image(ip)
            gt = ds_mod.load_label(lp)
            if img is None or gt is None or gt.shape != img.shape[:2]:
                done += len(keys)
                _update(tid, progress=done)
                continue
            for k in keys:
                t0 = time.time()
                _, mask = ENGINE.segment(img, k, threshold, min_area)
                stats[k]["times"].append(time.time() - t0)
                stats[k]["per"].append(mt.pixel_metrics(mask, gt))
                done += 1
                _update(tid, progress=done,
                        message="对比推理中 %d/%d" % (done, len(pairs) * len(keys)))

        rows = []
        for k in keys:
            agg = mt.aggregate(stats[k]["per"])
            spec = CFG["models"][k]
            rows.append({
                "model": k,
                "label": spec["label"],
                "params": ENGINE.get_model(k)["params"],
                "metrics": agg,
                "avg_ms": round(float(np.mean(stats[k]["times"])) * 1000, 1)
                if stats[k]["times"] else 0.0,
            })
        _update(tid, status="done", message="完成",
                result={"dataset": dataset, "split": split,
                        "threshold": threshold, "rows": rows})
    except Exception as e:
        _update(tid, status="failed", error="%s: %s" % (type(e).__name__, e),
                message="失败")


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    p = request.get_json(force=True) or {}
    model_key = _safe_key(p.get("model", "student"))
    tid = _new_task("evaluate", p)
    threading.Thread(target=_run_eval, daemon=True, args=(
        tid, p.get("dataset"), p.get("split", "test"), model_key,
        _parse_int(p.get("limit"), 50),
        _parse_float(p.get("threshold"), CFG["inference"]["threshold"]),
        _parse_int(p.get("min_area"), CFG["inference"]["min_area"]),
        bool(p.get("with_ods", True)),
    )).start()
    return jsonify({"ok": True, "task_id": tid})


@app.route("/api/compare", methods=["POST"])
def api_compare():
    p = request.get_json(force=True) or {}
    tid = _new_task("compare", p)
    threading.Thread(target=_run_compare, daemon=True, args=(
        tid, p.get("dataset"), p.get("split", "test"),
        _parse_int(p.get("limit"), 30),
        _parse_float(p.get("threshold"), CFG["inference"]["threshold"]),
        _parse_int(p.get("min_area"), CFG["inference"]["min_area"]),
    )).start()
    return jsonify({"ok": True, "task_id": tid})


@app.route("/api/task/<tid>")
def api_task(tid):
    with TASKS_LOCK:
        t = TASKS.get(tid)
        if not t:
            abort(404, "任务不存在")
        return jsonify(t)


# ---------------------------------------------------------------- 静态结果图
@app.route("/files/<path:rel>")
def files(rel):
    base = HERE
    target = os.path.normpath(os.path.join(base, rel))
    if not target.startswith(os.path.normpath(UPLOAD_DIR)) and \
       not target.startswith(os.path.normpath(RESULT_DIR)):
        abort(403)
    if not os.path.exists(target):
        abort(404)
    return send_file(target)


if __name__ == "__main__":
    print("数据根目录:", CFG["dataset_root"])
    print("计算设备  :", ENGINE.device)
    app.run(host="127.0.0.1", port=5000, debug=False)
