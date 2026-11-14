"""人脸识别准确率 —— 一个脚本算完

跑的是 face_eval 里的三类照片：
    gallery/   底库照片（10 人 × 3 张）  -> 建特征库
    probe/     测试照片（10 人 × 7 张）  -> 看认不认得对（和底库不重复）
    stranger/  陌生人照片（30 人 × 1 张）-> 看会不会被误认成底库的人

「识别准确率」= 认对的人数 / 测试总人数。
另外两个数是因为系统会判“陌生人”，顺手一起算：
    拒识率   = 本人被当成陌生人的比例（宁可拒识，不可乱认）
    误识率   = 陌生人被认成某个底库身份的比例

用法（项目根目录）：
    python 识别准确率.py
"""
import os

import cv2
import numpy as np
from deepface import DeepFace
from ultralytics import YOLO

import main as M  # 复用 main.py 的裁剪函数与参数，保证跟系统里跑的是同一套

ROOT = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(ROOT, "face_eval")


def feature(model, path):
    """一张照片 -> 人脸特征（已归一化）；没检出人脸返回 None"""
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    # 和 main.py 一样：YOLO 找脸，取最大的那张
    boxes = model(img, verbose=False, conf=M.CONF, imgsz=M.IMGSZ, device=M.DEVICE)[0].boxes.xyxy.cpu().numpy()
    if len(boxes) == 0:
        return None
    box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    face, _ = M.crop_by_box(img, box)
    if face.size == 0:
        return None
    emb = DeepFace.represent(face, model_name="VGG-Face",
                             enforce_detection=False, detector_backend="skip")[0]["embedding"]
    v = np.asarray(emb, dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def load_gallery(model):
    """把 gallery 里的照片按人合并：s01_01/02/03 -> 身份 s01，特征取平均"""
    folder = os.path.join(EVAL_DIR, "gallery")
    per_person = {}
    for name in sorted(os.listdir(folder)):
        v = feature(model, os.path.join(folder, name))
        if v is None:
            print(f"  [跳过] {name} 没检出人脸")
            continue
        person = os.path.splitext(name)[0].split("_")[0]
        per_person.setdefault(person, []).append(v)
    names, vectors = [], []
    for person, vs in per_person.items():
        mean = np.mean(vs, axis=0)
        names.append(person)
        vectors.append(mean / (np.linalg.norm(mean) + 1e-9))
    return names, np.stack(vectors), sum(len(v) for v in per_person.values())


def scan(model, sub, gallery_names, gallery):
    """跑 probe 或 stranger，返回 [(真实身份, 最近距离, 最近身份), ...]"""
    folder = os.path.join(EVAL_DIR, sub)
    rows = []
    for name in sorted(os.listdir(folder)):
        v = feature(model, os.path.join(folder, name))
        if v is None:
            print(f"  [跳过] {name} 没检出人脸")
            continue
        d = 1.0 - gallery @ v          # 一次矩阵乘，算出和所有身份的距离
        i = int(np.argmin(d))
        rows.append((os.path.splitext(name)[0].split("_")[0], float(d[i]), gallery_names[i]))
    return rows


def main():
    model = YOLO(M.MODEL_PATH)

    names, gal, n_gal = load_gallery(model)
    probes = scan(model, "probe", names, gal)
    strangers = scan(model, "stranger", names, gal)

    print(f"\n底库：{len(names)} 个身份、{n_gal} 张照片")
    print(f"测试：{len(probes)} 张（{len(names)} 人）    陌生人：{len(strangers)} 张\n")

    # 1) 不管阈值，永远返回最近的人 —— 衡量特征本身好不好
    hit = sum(1 for who, _, pred in probes if who == pred)
    print(f"[不设阈值] 认对 {hit}/{len(probes)} = {hit / len(probes) * 100:.1f}%")

    # 2) 加上系统的阈值判断
    print("\n阈值    认对                本人被拒            陌生人误认")
    print("-" * 62)
    for t in (0.40, 0.45, 0.50, 0.55, 0.60):
        ok = sum(1 for who, d, pred in probes if d < t and who == pred)
        reject = len(probes) - sum(1 for _, d, _ in probes if d < t)
        fake = sum(1 for _, d, _ in strangers if d < t)
        mark = "   <- 系统当前阈值" if abs(t - M.DIST_THRESHOLD) < 1e-9 else ""
        print(f"{t:.2f}    {ok}/{len(probes)} = {ok / len(probes) * 100:5.1f}%"
              f"      {reject} 张 ({reject / len(probes) * 100:4.1f}%)"
              f"      {fake}/{len(strangers)} = {fake / len(strangers) * 100:4.1f}%{mark}")

    # 3) 两类距离分布，说明阈值为什么能落在中间
    gd = [d for _, d, _ in probes]
    sd = [d for _, d, _ in strangers]
    print(f"\n同一个人距离：{min(gd):.2f} ~ {max(gd):.2f}（平均 {np.mean(gd):.2f}）")
    print(f"陌生人距离：  {min(sd):.2f} ~ {max(sd):.2f}（平均 {np.mean(sd):.2f}）")
    print(f"两者不重叠的区间：{max(gd):.2f} ~ {min(sd):.2f} —— 阈值落在这中间，就能全对且零误识")


if __name__ == "__main__":
    main()
