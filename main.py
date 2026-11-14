import cv2
import re
from ultralytics import YOLO
from deepface import DeepFace
import os
import numpy as np
import time

# ================= 基础配置 =================
MODEL_PATH = 'weights/best.pt'  # YOLOv8 模型路径
FACE_DB_DIR = 'face_db'  # 照片文件夹
DIST_THRESHOLD = 0.50  # 识别阈值：越小越严格

# ---- 检测参数----
DEVICE = 0
IMGSZ = 640
CONF = 0.5      # 置信度阈值

# ---- 识别降频 ----
RECOG_INTERVAL = 10
IOU_MATCH = 0.4   # 前后两帧的框重叠超过这个值，就认为是同一个人
TRACK_TTL = 15    # 连续这么多帧没再出现，就丢掉这条轨迹

# ---- 结果稳定 ----
SHARP_THRESHOLD = 120.0  # 人脸区域清晰度低于这个值（在走动/没对上焦）
VOTE_WINDOW = 3          # 最近几次识别结果参与投票：多帧一致才改身份
VOTE_MIN = 2             # 至少攒够这么多次才开始投票

# ---- 目标跟踪 ----
CENTER_MATCH = 0.6       # 框中心距离小于人脸尺寸的这个比例，也算同一个人（人动得快、框不重叠时用）


def is_sharp(img, threshold=SHARP_THRESHOLD):
    """人脸区域够不够清晰：缩到 112×112 后算 Laplacian 方差"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112))
    return cv2.Laplacian(gray, cv2.CV_64F).var() >= threshold


def crop_by_box(img, box):
    """按检测框裁出人脸，越界部分裁掉"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = map(int, box[:4])
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2], (x1, y1, x2, y2)


IMG_EXTS = ('.jpg', '.jpeg', '.png', '.webp')


def _list_face_db():
    """列出底库里的照片，产出 (身份名, 完整路径, 显示名) """
    for entry in sorted(os.listdir(FACE_DB_DIR)):
        path = os.path.join(FACE_DB_DIR, entry)
        if os.path.isdir(path):
            for f in sorted(os.listdir(path)):
                if f.lower().endswith(IMG_EXTS):
                    yield entry, os.path.join(path, f), f"{entry}/{f}"
        elif entry.lower().endswith(IMG_EXTS):
            stem = os.path.splitext(entry)[0].split('_')[0]
            yield re.sub(r'\d+$', '', stem) or stem, path, entry


def load_face_database(model):
    """预加载底库照片的特征，避免每次识别都重新计算"""
    known_encodings = []
    known_names = []
    faces = 0  # 成功提到底库特征的张数

    if not os.path.exists(FACE_DB_DIR):
        print(f"错误：找不到底库文件夹 {FACE_DB_DIR}")
        return known_encodings, known_names

    print("正在加载底库特征...")
    for person, img_path, shown_name in _list_face_db():
        try:
            img = cv2.imdecode(np.fromfile(img_path, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                print(f"照片 {shown_name} 读取失败，跳过")
                continue

            res = model(img, verbose=False, conf=CONF, imgsz=IMGSZ, device=DEVICE)[0]
            boxes = res.boxes.xyxy.cpu().numpy()
            if len(boxes) == 0:
                print(f"照片 {shown_name} 没检测到人脸，跳过")
                continue

            # 一张照片里有多张脸时，取最大的那张（离镜头最近）
            box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            face_img, _ = crop_by_box(img, box)
            if face_img.size == 0:
                continue

            objs = DeepFace.represent(img_path=face_img, model_name="VGG-Face",
                                      enforce_detection=False, detector_backend="skip")
            if len(objs) == 0:
                continue

            vec = np.asarray(objs[0]["embedding"], dtype=np.float32)
            vec /= (np.linalg.norm(vec) + 1e-9)
            known_encodings.append(vec)
            known_names.append(person)
            faces += 1
            print(f"  {shown_name} -> {person}")
        except Exception as e:
            print(f"照片 {shown_name} 提取特征失败: {e}")

    print(f"底库加载完成，共 {len(set(known_names))} 个身份、{faces} 张照片。")
    return known_encodings, known_names


def iou(a, b):
    """两个框 (x1, y1, x2, y2) 的交并比"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _size(b):
    return max(b[2] - b[0], b[3] - b[1], 1.0)


def match_score(box, track_box):
    """判断前后两帧的框是不是同一个人重叠够多（IoU 达标）直接算；"""
    v = iou(box, track_box)
    if v >= IOU_MATCH:
        return 1.0 + v

    cx, cy = _center(box)
    tx, ty = _center(track_box)
    d = ((cx - tx) ** 2 + (cy - ty) ** 2) ** 0.5
    s = _size(box)
    ratio = s / _size(track_box)
    if d < CENTER_MATCH * s and 0.6 <= ratio <= 1.8:
        return 0.5 * (1.0 - d / (CENTER_MATCH * s))
    return 0.0


def vote_identity(track, base):
    """多帧投票：最近几次识别里占多数的名字才算数只有连续多帧都指向同一个结果，才切换标签。"""
    votes = track.setdefault("votes", [])
    votes.append(base)
    if len(votes) > VOTE_WINDOW:
        del votes[0]
    if len(votes) < VOTE_MIN:
        return base

    counts = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts, key=counts.get)
    return best if counts[best] * 2 > len(votes) else base


def recognize_face(face_crop, gallery, known_names):
    """对一张已裁剪的人脸做识别，返回 (名字, 颜色, 距离)"""
    try:
        objs = DeepFace.represent(img_path=face_crop, model_name="VGG-Face",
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
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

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
            best_score = 0.0
            for t in tracks:
                if id(t) in used:
                    continue
                s = match_score(cur_box, t["box"])
                if s > best_score:
                    track, best_score = t, s

            # 3.2 命中轨迹且还没到重新识别的帧，直接沿用结果（每帧省一次 VGG-Face）
            #     注意：seen 记“最后出现”，last_recog 记“最后识别”，两者不能混用
            if track is not None and frame_idx - track["last_recog"] < RECOG_INTERVAL:
                name, color = track["name"], track["color"]
                track["box"], track["seen"] = cur_box, frame_idx
                used.add(id(track))
            else:
                # 3.3 新脸，或者到了该重算的帧
                face_crop = frame[y1:y2, x1:x2].copy()

                if track is not None and not is_sharp(face_crop):
                    # 人还在动（画面糊）：这一帧不作数，沿用上一次的结论，
                    # 而且不刷新 last_recog，下一帧接着试，停下来就能立刻认出来
                    name, color = track["name"], track["color"]
                    track["box"], track["seen"] = cur_box, frame_idx
                    used.add(id(track))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, name, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                    continue

                if gallery is None:
                    name, color = "Stranger", (0, 0, 255)
                else:
                    raw, _, dist = recognize_face(face_crop, gallery, known_names)
                    base = raw.split("(")[0]
                    if track is not None:
                        base = vote_identity(track, base)  # 多帧投票，单帧误判不换身份
                    if base == "Stranger":
                        name, color = f"Stranger({dist:.2f})", (0, 0, 255)
                    else:
                        name, color = base, (0, 255, 0)

                if track is None:
                    track = {"box": cur_box, "name": name, "color": color,
                             "seen": frame_idx, "last_recog": frame_idx, "votes": []}
                    tracks.append(track)
                else:
                    track.update(box=cur_box, name=name, color=color,
                                 seen=frame_idx, last_recog=frame_idx)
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
