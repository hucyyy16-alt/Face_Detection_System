import os

# ArcFace 的权重放在项目内的 _models 里，必须在 import deepface 之前设置
os.environ.setdefault("DEEPFACE_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_models"))

import cv2
import re
from ultralytics import YOLO
from deepface import DeepFace
import numpy as np
import time

# ================= 基础配置 =================
MODEL_PATH = 'weights/best.pt'  # YOLOv8 模型路径
MODEL_NAME = "ArcFace"  # 特征提取模型：VGG-Face(4096维) 换成 ArcFace(512维)
FACE_DB_DIR = 'face_db'  # 照片文件夹
DIST_THRESHOLD = 0.50  # 识别阈值：越小越严格（ORL 实验：0.45->98.6%，0.50->100%，误识率都是 0）
MERGE_DIST = 0.50      # 底库里两张照片特征距离小于这个值，就当作同一个人

# ---- 检测参数----
DEVICE = 0
IMGSZ = 640
CONF = 0.5      # 置信度阈值

# ---- 识别降频 ----
RECOG_INTERVAL = 10
IOU_MATCH = 0.4   # 前后两帧的框重叠超过这个值，就认为是同一个人
TRACK_TTL = 15    # 连续这么多帧没再出现，就丢掉这条轨迹

def crop_by_box(img, box):
    """按检测框裁出人脸，越界部分裁掉"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


def load_face_database(model):
    """预加载底库照片的特征，避免每次识别都重新计算

    注意：底库和实时画面必须用"同一套"裁剪方式，否则两边特征不可比。
    这里统一用 YOLO 检测人脸 + DeepFace(skip) 提特征，
    与 recognize_face() 里的处理完全一致。

    文件名规则：姓名_序号.jpg（hu_01.jpg、hu_02.jpg 是同一个人）。
    如果文件名没有按这个规则起，也会按特征距离自动合并：
    两个人脸特征距离小于 MERGE_DIST 时，当作同一个人的不同照片。
    """
    known_encodings = []
    known_names = []
    faces = []  # [(姓名, 单位特征), ...]

    if not os.path.exists(FACE_DB_DIR):
        print(f"错误：找不到底库文件夹 {FACE_DB_DIR}")
        return known_encodings, known_names

    print("正在加载底库特征...")
    for file_name in sorted(os.listdir(FACE_DB_DIR)):
        if file_name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
            img_path = os.path.join(FACE_DB_DIR, file_name)
            try:
                # cv2.imread
                img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    print(f"照片 {file_name} 读取失败，跳过")
                    continue

                res = model(img, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)[0]
                boxes = res.boxes.xyxy.cpu().numpy()
                if len(boxes) == 0:
                    print(f"照片 {file_name} 没检测到人脸，跳过")
                    continue

                # 一张照片里有多张脸时，取最大的那张（离镜头最近）
                box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                face_img = prepare_face(img, box)
                if face_img.size == 0:
                    continue

                objs = DeepFace.represent(img_path=face_img, model_name=MODEL_NAME,
                                          enforce_detection=False, detector_backend="skip")
                if len(objs) > 0:
                    # 文件名 "hu_01.jpg" -> 身份 "hu"
                    stem = os.path.splitext(file_name)[0].split('_')[0]
                    person = re.sub(r'\d+$', '', stem) or stem  # hu1 -> hu
                    vec = np.asarray(objs[0]["embedding"], dtype=np.float32)
                    vec /= (np.linalg.norm(vec) + 1e-9)
                    faces.append((person, vec))
                    print(f"  {file_name} -> {person}")
            except Exception as e:
                print(f"照片 {file_name} 提取特征失败: {e}")

    # 同一个人可能有好几张照片：距离足够近的算同一个身份，特征取平均
    identities = []  # [{"name": 姓名, "vecs": [...], "mean": 平均特征}]
    for person, vec in faces:
        for it in identities:
            if 1.0 - float(it["mean"] @ vec) < MERGE_DIST:
                it["vecs"].append(vec)
                mean = np.mean(it["vecs"], axis=0)
                it["mean"] = mean / (np.linalg.norm(mean) + 1e-9)
                break
        else:
            identities.append({"name": person, "vecs": [vec], "mean": vec})

    for it in identities:
        known_encodings.append(it["mean"])
        known_names.append(it["name"])

    print(f"底库加载完成，共 {len(known_names)} 个身份、{len(faces)} 张照片。")
    return known_encodings, known_names


# ---------- 人脸对齐（ArcFace 的模型是在对齐后的 112×112 上训练的） ----------
ALIGN = True  # 关掉它就退回“直接裁框”的老做法，方便对比
_YUNET = None
_TEMPLATE = np.array([[38.2946, 51.6963],   # 左眼
                      [73.5318, 51.5014],   # 右眼
                      [56.0252, 71.7366],   # 鼻尖
                      [41.5493, 92.3655],   # 左嘴角
                      [70.7299, 92.2041]],  # 右嘴角
                     dtype=np.float32)


def _yunet():
    """懒加载 YuNet，只用来取 5 个关键点"""
    global _YUNET
    if _YUNET is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "_models", "face_detection_yunet_2023mar.onnx")
        try:
            _YUNET = cv2.FaceDetectorYN.create(path, "", (320, 320), 0.6, 0.3, 5000)
        except cv2.error:
            # OpenCV 的 dnn 打不开中文路径，复制一份到临时目录再加载
            import shutil
            import tempfile
            tmp = os.path.join(tempfile.gettempdir(), "yunet_face.onnx")
            shutil.copyfile(path, tmp)
            _YUNET = cv2.FaceDetectorYN.create(tmp, "", (320, 320), 0.6, 0.3, 5000)
    return _YUNET


def prepare_face(img, box):
    """裁出人脸 -> 按 5 点关键点摆正到 112×112；取不到关键点时退回原裁剪"""
    face, _ = crop_by_box(img, box)
    if face.size == 0 or not ALIGN:
        return face

    big = cv2.resize(face, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)  # 小图放大再找点
    h, w = big.shape[:2]
    det = _yunet()
    det.setInputSize((w, h))
    _, faces = det.detect(big)
    if faces is None or len(faces) == 0:
        return face

    pts = faces[0][4:14].reshape(5, 2).astype(np.float32)
    M, _ = cv2.estimateAffinePartial2D(pts, _TEMPLATE, method=cv2.LMEDS)
    if M is None:
        return face
    return cv2.warpAffine(big, M, (112, 112), borderValue=0)


def iou(a, b):
    """两个框 (x1, y1, x2, y2) 的交并比"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def recognize_face(face_crop, gallery, known_names):
    """对一张已裁剪的人脸做识别，返回 (名字, 颜色, 距离)"""
    try:
        objs = DeepFace.represent(img_path=face_crop, model_name=MODEL_NAME,
                                  enforce_detection=False, detector_backend="skip")
        if len(objs) == 0:
            return "Stranger", (0, 0, 255), 9.9
        vec = np.asarray(objs[0]["embedding"], dtype=np.float32)
        vec = vec / (np.linalg.norm(vec) + 1e-9)

        # 底库矩阵已经归一化，一次矩阵乘法就能算出所有余弦距离
        dists = 1.0 - gallery @ vec
        idx = int(np.argmin(dists))
        dist = float(dists[idx])
        if dist < DIST_THRESHOLD:
            return known_names[idx], (0, 255, 0), dist
        return f"Stranger({dist:.2f})", (0, 0, 255), dist
    except Exception:
        return "Stranger", (0, 0, 255), 9.9


def main():
    # 1. 初始化模型和底库
    print("正在加载 YOLO 模型...")
    model = YOLO(MODEL_PATH)
    known_encodings, known_names = load_face_database(model)

    # 底库特征拼成一个矩阵，识别时一次矩阵乘算完所有距离
    if len(known_encodings) > 0:
        gallery = np.asarray(known_encodings, dtype=np.float32)
        gallery = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-9)
    else:
        gallery = None

    # 2. 打开摄像头
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracks = []      # 每个人一条轨迹：{"box", "name", "color", "seen"}
    frame_idx = 0
    prev_time = time.time()
    print("系统已启动，按 'q' 键退出。")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头画面！")
            break
        frame_idx += 1

        # 3. YOLO 检测（GPU + 固定输入尺寸）
        results = model(frame, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)
        boxes = results[0].boxes.xyxy.cpu().numpy()

        h, w = frame.shape[:2]
        used = set()  # 这一帧已经被认领的轨迹，避免两条轨迹抢同一张脸

        for box in boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            # 防止越界
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue

            # 3.1 先看这张脸是不是上一帧的某个人
            cur_box = (x1, y1, x2, y2)
            track = None
            best_iou = IOU_MATCH
            for t in tracks:
                if id(t) in used:
                    continue
                v = iou(cur_box, t["box"])
                if v > best_iou:
                    track, best_iou = t, v

            # 3.2 命中轨迹且还没到重新识别的帧，直接沿用结果（每帧省一次 VGG-Face）
            if track is not None and frame_idx - track["seen"] < RECOG_INTERVAL:
                name, color = track["name"], track["color"]
                track["box"], track["seen"] = cur_box, frame_idx
                used.add(id(track))
            else:
                # 3.3 新脸，或者到了该重算的帧
                if gallery is None:
                    name, color = "Stranger", (0, 0, 255)
                else:
                    face_crop = prepare_face(frame, cur_box)
                    name, color, _ = recognize_face(face_crop, gallery, known_names)

                if track is None:
                    track = {"box": cur_box, "name": name, "color": color, "seen": frame_idx}
                    tracks.append(track)
                else:
                    track.update(box=cur_box, name=name, color=color, seen=frame_idx)
                used.add(id(track))

            # 4. 画框与文字
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 5. 清理长时间没出现的轨迹
        tracks = [t for t in tracks if frame_idx - t["seen"] < TRACK_TTL]

        # 6. 计算并显示 FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Face System - Detection & Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
