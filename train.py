from ultralytics import YOLO
import os

# 1. 加载官方预训练权重
model = YOLO('yolov8n.pt')

# 2. 开始训练
# imgsz=640: 图像尺寸
# batch=16: 批大小
# mosaic=1.0: 马赛克增强提升小脸检测能力
# patience=20: 如果20轮精度不提升，提前停止
results = model.train(
    data='dataset/dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,
    workers=0,      # Windows下如果报错，改成 0
    project='runs/train',
    name='face_v8_precision',
    exist_ok=True
)

print("训练完成！")
