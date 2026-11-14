"""人脸识别准确率评测

数据集：AT&T / ORL 人脸库（40 人 × 10 张，92×112 灰度正面照）
  face_eval/gallery  前 10 人各 3 张  -> 入库
  face_eval/probe    前 10 人各 7 张  -> 测试（与入库照不重叠）
  face_eval/stranger 后 30 人各 1 张  -> 陌生人，用来测误识率

流程与 main.py 完全一致：YOLO 找脸 -> 裁紧框 -> DeepFace(VGG-Face, skip) 提特征
-> 余弦距离 -> 最近的越过阈值就认，否则判陌生人。

指标：
  Top-1 准确率  测试照里被认对的人脸占比
  拒识率        本人被当成陌生人的占比
  陌生人误识率  陌生人被认成某个底库身份的占比

用法：python 比较实验/code/eval_recognition.py
"""
import os
import sys
import json
import glob
import time

import cv2
import numpy as np
from ultralytics import YOLO
from deepface import DeepFace

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import main as M  # 复用 crop_by_box / 阈值 / 模型配置

EVAL_DIR = os.path.join(ROOT, "face_eval")
OUT_DIR = os.path.join(ROOT, "比较实验", "03_人脸识别准确率")
THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(11)]  # 0.20 ~ 0.70


def list_images(folder):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    files = []
    for e in exts:
        files += glob.glob(os.path.join(folder, e))
    return sorted(files)


def identity_of(path):
    """s01_04.png -> s01"""
    return os.path.splitext(os.path.basename(path))[0].split("_")[0]


def embed(path, model):
    """读图 -> YOLO 找脸 -> 裁紧框 -> VGG-Face 提特征（与 main.py 同一套）"""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, False
    res = model(img, verbose=False, conf=M.CONF, imgsz=M.IMGSZ, device=M.DEVICE)[0]
    boxes = res.boxes.xyxy.cpu().numpy()
    detected = len(boxes) > 0
    if detected:
        box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        face, _ = M.crop_by_box(img, box)
    else:
        face = img  # 兜底：没检测到就用整张图（ORL 本身就是裁好的脸）
    if face.size == 0:
        return None, detected
    objs = DeepFace.represent(img_path=face, model_name="VGG-Face",
                              enforce_detection=False, detector_backend="skip")
    vec = np.asarray(objs[0]["embedding"], dtype=np.float32)
    return vec / (np.linalg.norm(vec) + 1e-9), detected


def main():
    model = YOLO(os.path.join(ROOT, M.MODEL_PATH))
    paths = {
        "gallery": list_images(os.path.join(EVAL_DIR, "gallery")),
        "probe": list_images(os.path.join(EVAL_DIR, "probe")),
        "stranger": list_images(os.path.join(EVAL_DIR, "stranger")),
    }
    print(f"gallery {len(paths['gallery'])} 张 / probe {len(paths['probe'])} 张 / "
          f"stranger {len(paths['stranger'])} 张")

    # ---------- 提特征 ----------
    t0 = time.time()
    n_embed = 0
    gallery_vecs, detect_ok, detect_all = {}, 0, 0
    for p in paths["gallery"]:
        v, det = embed(p, model)
        detect_all += 1
        detect_ok += det
        n_embed += 1
        if v is not None:
            gallery_vecs.setdefault(identity_of(p), []).append(v)

    probes = []
    for p in paths["probe"]:
        v, det = embed(p, model)
        detect_all += 1
        detect_ok += det
        n_embed += 1
        if v is not None:
            probes.append((identity_of(p), v))

    stranger_vecs = []
    for p in paths["stranger"]:
        v, det = embed(p, model)
        detect_all += 1
        detect_ok += det
        n_embed += 1
        if v is not None:
            stranger_vecs.append(v)
    embed_ms = (time.time() - t0) * 1000 / max(n_embed, 1)

    ids = sorted(gallery_vecs)
    print(f"身份 {len(ids)} 个：{ids}")
    print(f"平均每张 {embed_ms:.1f} ms（含 YOLO 检测），检测到脸 {detect_ok}/{detect_all}")

    # ---------- 两种入库方式 ----------
    # 平均：同一个人的 3 张取平均；单张：只用第一张
    gallery_mean = np.stack([np.mean(gallery_vecs[i], axis=0) for i in ids])
    gallery_mean /= np.linalg.norm(gallery_mean, axis=1, keepdims=True) + 1e-9
    gallery_first = np.stack([gallery_vecs[i][0] for i in ids])

    def distances(gallery):
        P = np.stack([v for _, v in probes])
        D = 1.0 - P @ gallery.T          # probe × 身份
        S = np.stack(stranger_vecs)
        S = 1.0 - S @ gallery.T          # 陌生人 × 身份
        return D, S

    truth_idx = np.array([ids.index(name) for name, _ in probes])
    result = {
        "dataset": "AT&T/ORL (40 人 x 10 张)",
        "n_identity": len(ids),
        "n_gallery_photo": len(paths["gallery"]),
        "n_probe": len(probes),
        "n_stranger": len(stranger_vecs),
        "detect_hit": detect_ok,
        "detect_total": detect_all,
        "embed_ms": round(embed_ms, 1),
        "gallery_mode": {},
    }

    for mode, gallery in (("mean", gallery_mean), ("first", gallery_first)):
        D, S = distances(gallery)
        pred = D.argmin(axis=1)
        dmin = D.min(axis=1)
        sdist = S.min(axis=1)
        sweep = []
        for T in THRESHOLDS:
            accepted = dmin < T
            correct = (pred == truth_idx) & accepted
            sweep.append({
                "T": T,
                "top1": round(float(correct.mean()), 4),
                "reject": round(float(1 - accepted.mean()), 4),
                "far": round(float((sdist < T).mean()), 4),
            })
        result["gallery_mode"][mode] = {
            "top1_no_reject": round(float((pred == truth_idx).mean()), 4),
            "sweep": sweep,
            "genuine_mean": round(float(dmin.mean()), 4),
            "genuine_max": round(float(dmin.max()), 4),
            "stranger_mean": round(float(sdist.mean()), 4),
            "stranger_min": round(float(sdist.min()), 4),
            "wrong_ids": [
                {"true": ids[truth_idx[k]], "pred": ids[pred[k]], "dist": round(float(dmin[k]), 3)}
                for k in range(len(probes)) if pred[k] != truth_idx[k]
            ],
        }

    # 系统默认阈值下的逐人表现（用平均入库）
    D, S = distances(gallery_mean)
    pred, dmin = D.argmin(axis=1), D.min(axis=1)
    per_id = {}
    for name in ids:
        idx = [k for k in range(len(probes)) if probes[k][0] == name]
        ok = sum((pred[k] == truth_idx[k]) and (dmin[k] < M.DIST_THRESHOLD) for k in idx)
        per_id[name] = {"n": len(idx), "ok": int(ok),
                        "acc": round(ok / len(idx), 3),
                        "mean_dist": round(float(dmin[idx].mean()), 3)}
    result["per_identity"] = per_id
    result["dist_threshold"] = M.DIST_THRESHOLD
    result["genuine_dists"] = [round(float(x), 3) for x in dmin]
    result["stranger_dists"] = [round(float(x), 3) for x in S.min(axis=1)]

    os.makedirs(os.path.join(OUT_DIR, "data"), exist_ok=True)
    with open(os.path.join(OUT_DIR, "data", "recog.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------- 控制台表格 ----------
    for mode, label in (("mean", "3 张平均入库"), ("first", "只存 1 张")):
        r = result["gallery_mode"][mode]
        print(f"\n[{label}] 不拒识 Top-1 = {r['top1_no_reject']:.1%}")
        print(f"{'阈值':>6}{'Top-1':>10}{'拒识率':>10}{'误识率':>10}")
        for row in r["sweep"]:
            print(f"{row['T']:>6.2f}{row['top1']:>10.1%}{row['reject']:>10.1%}{row['far']:>10.1%}")
        if r["wrong_ids"]:
            print("认错的样本:", r["wrong_ids"])

    print(f"\n写入 {os.path.join(OUT_DIR, 'data', 'recog.json')}")


if __name__ == "__main__":
    main()
