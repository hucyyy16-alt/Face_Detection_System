"""
识别准确率对比：同一个测试集上，比较三种“认人”的做法

    A. VGG-Face  + 直接裁框      （main.py 现在的做法）
    B. ArcFace   + 直接裁框      （只换模型，预处理不变）
    C. ArcFace   + 5 点对齐      （换模型 + 换预处理，见 main_arcface.py）

测试集：face_eval/ 下的 ORL 人脸（10 人，30 张入库、70 张测试，另 30 个陌生人）。
每张测试图先按“原图 / 轻度 / 中度 / 重度”四档做劣化（旋转、缩放、模糊、噪点、
亮度、JPEG 压缩），再送进识别网络，比较谁更抗造。

为了单独考察“识别器”，检测统一在原图上做（YOLO 在原图上 70/70 全检出），
劣化只作用于后面送进网络的那块人脸——否则旋转 10° 就会让检出率掉到 73%，
测出来的是检测器的锅，不是识别器的锅。

跑法：python 识别准确率_对比.py        （约 2 分钟）
"""

import os
import shutil
import tempfile

import cv2
import numpy as np
from ultralytics import YOLO

import main as VGG          # 原方法，不要改
import main_arcface as ARC  # 复制版：ArcFace + 5 点对齐

GALLERY_DIR = "face_eval/gallery"
PROBE_DIR = "face_eval/probe"
STRANGER_DIR = "face_eval/stranger"

# 四档劣化参数：ang 旋转角, sc 缩放, blur 高斯模糊半径, noise 噪声标准差,
#              gamma 亮度（<1 变暗）, q JPEG 质量
LEVELS = {
    "原图": dict(ang=0, sc=1.0, blur=0, noise=0, gamma=1.0, q=100),
    "轻度": dict(ang=8, sc=0.95, blur=0.5, noise=2, gamma=0.85, q=75),
    "中度": dict(ang=12, sc=0.90, blur=0.8, noise=4, gamma=0.70, q=50),
    "重度": dict(ang=16, sc=0.85, blur=1.1, noise=6, gamma=0.55, q=30),
}


def read_img(path):
    """cv2.imread 读不了中文路径，用 fromfile + imdecode"""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def degrade(img, ang, sc, blur, noise, gamma, q):
    """模拟“不配合”的拍照条件（整张图先变难，再按原检测框裁脸）"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise:
        img = np.clip(img + np.random.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    if gamma != 1.0:
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        img = cv2.LUT(img, lut)
    if q < 100:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def face_of(mod, img, box):
    """不同实现取人脸的方式不同：main.py 只裁框，main_arcface.py 还会摆正"""
    if hasattr(mod, "prepare_face"):
        return mod.prepare_face(img, box)
    face, _ = mod.crop_by_box(img, box)
    return face


def embedding(mod, model_name, face):
    obj = mod.DeepFace.represent(face, model_name=model_name,
                                 enforce_detection=False, detector_backend="skip")
    v = np.asarray(obj[0]["embedding"], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def biggest_box(res):
    boxes = res.boxes.xyxy.cpu().numpy()
    if len(boxes) == 0:
        return None
    return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


def build_gallery(mod, yolo, model_name):
    """每个身份取平均特征，返回（身份名列表，归一化后的特征矩阵）"""
    groups = {}
    for f in sorted(os.listdir(GALLERY_DIR)):
        name = os.path.splitext(f)[0].split("_")[0]
        img = read_img(os.path.join(GALLERY_DIR, f))
        box = biggest_box(yolo(img, verbose=False, conf=mod.CONF,
                               imgsz=mod.IMGSZ, device=mod.DEVICE)[0])
        if img is None or box is None:
            continue
        face = face_of(mod, img, box)
        groups.setdefault(name, []).append(embedding(mod, model_name, face))

    names, vecs = [], []
    for n in sorted(groups):
        m = np.mean(groups[n], axis=0)
        names.append(n)
        vecs.append(m / (np.linalg.norm(m) + 1e-9))
    return names, np.stack(vecs)


def main():
    yolo = YOLO(VGG.MODEL_PATH)

    probes, strangers = [], []
    for sub, bucket in ((PROBE_DIR, probes), (STRANGER_DIR, strangers)):
        for f in sorted(os.listdir(sub)):
            path = os.path.join(sub, f)
            img = read_img(path)
            box = biggest_box(yolo(img, verbose=False, conf=VGG.CONF,
                                   imgsz=VGG.IMGSZ, device=VGG.DEVICE)[0])
            if box is None:
                continue
            name = os.path.splitext(f)[0].split("_")[0] if sub == PROBE_DIR else None
            bucket.append((name, path, box))

    print(f"底库 {len(os.listdir(GALLERY_DIR))} 张（10 个身份）/ "
          f"测试 {len(probes)} 张 / 陌生人 {len(strangers)} 张\n")
    print(f"{'方法':<24}{'退化':<6}{'认对':>10}{'误认':>10}{'阈值':>8}")
    print("-" * 58)

    for label, mod, model_name in (
            ("A. VGG-Face（原方法）", VGG, "VGG-Face"),
            ("B. ArcFace（只换模型）", ARC, "ArcFace"),
            ("C. ArcFace + 5点对齐", ARC, "ArcFace")):
        if label.startswith("B."):
            mod.ALIGN = False
        if label.startswith("C."):
            mod.ALIGN = True

        names, gallery = build_gallery(mod, yolo, model_name)

        for lname, level in LEVELS.items():
            right, total = 0, 0
            genuine, stranger_d = [], []
            for truth, path, box in probes:
                img = degrade(read_img(path), **level)
                vec = embedding(mod, model_name, face_of(mod, img, box))
                d = 1.0 - gallery @ vec
                right += truth == names[int(np.argmin(d))]
                genuine.append(float(d.min()))
                total += 1

            fa_hit = 0
            for _, path, box in strangers:
                img = degrade(read_img(path), **level)
                vec = embedding(mod, model_name, face_of(mod, img, box))
                dm = float((1.0 - gallery @ vec).min())
                stranger_d.append(dm)
                fa_hit += dm < 0.50

            print(f"{label:<24}{lname:<6}{right:>5}/{total:<4}"
                  f"{fa_hit / len(strangers) * 100:>6.1f}%{'':>4}@0.50")
            print(f"{'':<24}{'':<6}同人 {min(genuine):.2f}~{max(genuine):.2f}"
                  f"（均值 {np.mean(genuine):.2f}）｜陌生人 {min(stranger_d):.2f}~{max(stranger_d):.2f}"
                  f"（均值 {np.mean(stranger_d):.2f}）")

        print("-" * 58)

    print("\n认对 = 70 张测试照里认对人名的张数；误认 = 30 个陌生人被判成某个身份的比例。")


if __name__ == "__main__":
    main()
