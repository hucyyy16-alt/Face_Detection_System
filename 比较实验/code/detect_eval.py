# -*- coding: utf-8 -*-
"""
人脸检测方法对比实验：Haar 级联 vs YOLOv8n

用法（在项目根目录执行）：
    python 比较实验/code/detect_eval.py main     # 主对比表（WIDER val 抽样）
    python 比较实验/code/detect_eval.py sweep    # 参数扫描
    python 比较实验/code/detect_eval.py light    # 光照鲁棒性
    python 比较实验/code/detect_eval.py speed    # 视频上的速度对比

结果统一写到 比较实验/02_YOLO与Haar对比/data/*.json。
评测协议：
    - 检测框与真值框按 IoU >= 0.5 做一对一贪婪匹配
    - TP：匹配上的检测框；FP：未匹配的检测框；FN：未匹配的真值框
    - 额外按人脸面积占比分桶统计召回率
"""
import json
import os
import random
import sys
import time

import cv2
import numpy as np

# 项目根 = 本文件上三级（比较实验/code/detect_eval.py -> 根），换机器也能跑
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VAL_IMG = os.path.join(ROOT, "dataset", "images", "val")
VAL_LAB = os.path.join(ROOT, "dataset", "labels", "val")
OUT_DIR = os.path.join(ROOT, "比较实验", "02_YOLO与Haar对比", "data")
VIDEO = os.path.join(ROOT, "video_detect_comparation.mp4")
WEIGHTS = os.path.join(ROOT, "weights", "best.pt")
CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

os.makedirs(OUT_DIR, exist_ok=True)
_cas = cv2.CascadeClassifier(CASCADE)
_model = None


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(WEIGHTS)
    return _model


# ---------------------------------------------------------------- 基础工具
def list_images():
    names = [f for f in os.listdir(VAL_IMG) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    return sorted(os.path.join(VAL_IMG, n) for n in names)


def imread_u(path):
    """Windows 下 cv2.imread 不支持中文路径，用 imdecode 兜底。"""
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def load_gt(img_path, w, h):
    base = os.path.splitext(os.path.basename(img_path))[0]
    lab = os.path.join(VAL_LAB, base + ".txt")
    gts = []
    if not os.path.exists(lab):
        return gts
    for line in open(lab, encoding="utf-8"):
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = map(float, p[1:5])
        x1, y1 = (cx - bw / 2) * w, (cy - bh / 2) * h
        x2, y2 = (cx + bw / 2) * w, (cy + bh / 2) * h
        gts.append([x1, y1, x2, y2])
    return gts


def iou_matrix(dets, gts):
    if not dets or not gts:
        return np.zeros((len(dets), len(gts)))
    d = np.array(dets, dtype=np.float32)[:, :4]
    g = np.array(gts, dtype=np.float32)
    x1 = np.maximum(d[:, None, 0], g[None, :, 0])
    y1 = np.maximum(d[:, None, 1], g[None, :, 1])
    x2 = np.minimum(d[:, None, 2], g[None, :, 2])
    y2 = np.minimum(d[:, None, 3], g[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_d = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    area_g = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
    union = area_d[:, None] + area_g[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def greedy_match(dets, gts, thr=0.5):
    """返回 (tp, fp, fn, 匹配上的真值下标集合)"""
    if not dets:
        return 0, 0, len(gts), set()
    if not gts:
        return 0, len(dets), 0, set()
    m = iou_matrix(dets, gts)
    pairs = [(m[i, j], i, j) for i in range(m.shape[0]) for j in range(m.shape[1]) if m[i, j] >= thr]
    pairs.sort(reverse=True)
    used_d, used_g = set(), set()
    for _, i, j in pairs:
        if i in used_d or j in used_g:
            continue
        used_d.add(i)
        used_g.add(j)
    return len(used_d), len(dets) - len(used_d), len(gts) - len(used_g), used_g


# ---------------------------------------------------------------- 检测器
def haar_detect(img, scale=1.1, neigh=5, min_size=16):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = _cas.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neigh,
                                  minSize=(min_size, min_size))
    return [[int(x), int(y), int(x + w), int(y + h), 1.0] for (x, y, w, h) in faces]


def yolo_detect(img, conf=0.5, imgsz=640):
    r = get_model().predict(img, imgsz=imgsz, conf=conf, verbose=False, device=0)[0]
    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    return [[float(a), float(b), float(c), float(d), float(s)]
            for (a, b, c, d), s in zip(xyxy, scores)]


# ---------------------------------------------------------------- 评测主循环
def run_eval(files, detector, **kw):
    tp = fp = fn = 0
    n_faces = 0
    frames_ok = 0
    times = []
    buckets = {"small": [0, 0], "medium": [0, 0], "large": [0, 0]}  # [命中, 总数]
    total = 0
    # 预热：第一次调用包含模型加载 / CUDA 初始化，不能计入单帧耗时
    if files:
        warm = imread_u(files[0])
        if warm is not None:
            try:
                detector(warm, **kw)
            except Exception:
                pass
    for path in files:
        img = imread_u(path)
        if img is None:
            continue
        h, w = img.shape[:2]
        gts = load_gt(path, w, h)
        t0 = time.perf_counter()
        dets = detector(img, **kw)
        times.append((time.perf_counter() - t0) * 1000)
        _tp, _fp, _fn, matched = greedy_match(dets, gts, 0.5)
        tp += _tp
        fp += _fp
        fn += _fn
        n_faces += len(gts)
        total += 1
        if _fn == 0 and _fp == 0:
            frames_ok += 1
        for j, g in enumerate(gts):
            area = (g[2] - g[0]) * (g[3] - g[1]) / float(w * h)
            key = "small" if area < 0.005 else ("medium" if area < 0.02 else "large")
            buckets[key][1] += 1
            if j in matched:
                buckets[key][0] += 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return {
        "images": total, "faces": n_faces,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(P, 4), "recall": round(R, 4), "f1": round(F1, 4),
        "fp_per_frame": round(fp / total, 2) if total else 0,
        "fn_per_frame": round(fn / total, 2) if total else 0,
        "perfect_frame_rate": round(frames_ok / total * 100, 1) if total else 0,
        "ms_per_frame": round(float(np.mean(times)), 1) if times else 0,
        "bucket": {k: {"hit": v[0], "total": v[1],
                       "recall": round(v[0] / v[1], 4) if v[1] else 0}
                   for k, v in buckets.items()},
    }


def sample_files(n, seed=0):
    files = list_images()
    if n >= len(files):
        return files
    return sorted(random.Random(seed).sample(files, n))


# ---------------------------------------------------------------- 场景
def stage_main():
    files = sample_files(1500)
    print(f"[main] {len(files)} images", flush=True)
    res = {}
    res["haar_1.1_5"] = run_eval(files, haar_detect, scale=1.1, neigh=5)
    print("[main] haar done", res["haar_1.1_5"], flush=True)
    for conf in (0.25, 0.5):
        key = f"yolo_conf{conf}"
        res[key] = run_eval(files, yolo_detect, conf=conf, imgsz=640)
        print("[main]", key, res[key], flush=True)
    json.dump(res, open(os.path.join(OUT_DIR, "main.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def stage_sweep():
    files = sample_files(300, seed=1)
    print(f"[sweep] {len(files)} images", flush=True)
    res = {"haar": [], "yolo": []}
    for scale in (1.05, 1.1, 1.3):
        for neigh in (3, 5, 8):
            r = run_eval(files, haar_detect, scale=scale, neigh=neigh)
            r.update({"scale": scale, "neigh": neigh})
            res["haar"].append(r)
            print(f"[sweep] haar {scale}/{neigh} P={r['precision']} R={r['recall']} "
                  f"ms={r['ms_per_frame']}", flush=True)
    for conf in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        r = run_eval(files, yolo_detect, conf=conf, imgsz=640)
        r.update({"conf": conf})
        res["yolo"].append(r)
        print(f"[sweep] yolo conf={conf} P={r['precision']} R={r['recall']}", flush=True)
    json.dump(res, open(os.path.join(OUT_DIR, "sweep.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def stage_light():
    files = sample_files(250, seed=2)
    print(f"[light] {len(files)} images", flush=True)
    res = []
    for gamma in (0.4, 0.6, 1.0, 1.4, 1.8, 2.2):
        def det_haar(img, _g=gamma):
            if _g != 1.0:
                img = np.clip(((img / 255.0) ** _g) * 255.0, 0, 255).astype(np.uint8)
            return haar_detect(img, 1.1, 5)

        def det_yolo(img, _g=gamma):
            if _g != 1.0:
                img = np.clip(((img / 255.0) ** _g) * 255.0, 0, 255).astype(np.uint8)
            return yolo_detect(img, 0.5, 640)

        rh = run_eval(files, det_haar)
        ry = run_eval(files, det_yolo)
        res.append({"gamma": gamma, "haar": rh, "yolo": ry})
        print(f"[light] gamma={gamma} haar P={rh['precision']} R={rh['recall']} | "
              f"yolo P={ry['precision']} R={ry['recall']}", flush=True)
    json.dump(res, open(os.path.join(OUT_DIR, "light.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


def stage_speed():
    os.chdir(ROOT)  # VideoCapture 同样不支持中文路径，切到项目根用相对名
    cap = cv2.VideoCapture("video_detect_comparation.mp4")
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    idx = 0
    while len(frames) < 120:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % 5 == 0:
            frames.append(cv2.resize(fr, (1280, 720)))
        idx += 1
    cap.release()
    print(f"[speed] {len(frames)} frames from {fps_src:.2f} fps source", flush=True)
    res = {"frames": len(frames), "src_fps": round(float(fps_src), 2), "runs": {}}

    for name, fn, kw in (
        ("haar_1.1_5_720p", haar_detect, dict(scale=1.1, neigh=5)),
        ("haar_1.1_5_1080p", None, None),
        ("yolo_640_720p", yolo_detect, dict(conf=0.5, imgsz=640)),
    ):
        if fn is None:
            continue
        ts = []
        counts = []
        for fr in frames:
            t0 = time.perf_counter()
            d = fn(fr, **kw)
            ts.append((time.perf_counter() - t0) * 1000)
            counts.append(len(d))
        res["runs"][name] = {
            "ms": round(float(np.mean(ts)), 1),
            "fps": round(1000 / float(np.mean(ts)), 1),
            "det_per_frame": round(float(np.mean(counts)), 2),
        }
        print(f"[speed] {name}: {res['runs'][name]}", flush=True)

    # Haar 原生 4K（不缩放）
    cap = cv2.VideoCapture("video_detect_comparation.mp4")
    ts = []
    for _ in range(20):
        ok, fr = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        haar_detect(fr, 1.1, 5)
        ts.append((time.perf_counter() - t0) * 1000)
    cap.release()
    res["runs"]["haar_1.1_5_4k"] = {"ms": round(float(np.mean(ts)), 1),
                                    "fps": round(1000 / float(np.mean(ts)), 1)}
    print(f"[speed] haar 4k: {res['runs']['haar_1.1_5_4k']}", flush=True)

    json.dump(res, open(os.path.join(OUT_DIR, "speed.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "main"
    {"main": stage_main, "sweep": stage_sweep,
     "light": stage_light, "speed": stage_speed}[stage]()
    print("DONE", stage, flush=True)
