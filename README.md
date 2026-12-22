# 人脸检测与识别系统

> **YOLOv8n face detection + VGG-Face recognition — with reproducible Haar-baseline and accuracy experiments on WIDER FACE / ORL.**

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![YOLOv8n](https://img.shields.io/badge/detector-YOLOv8n-orange) ![VGG-Face](https://img.shields.io/badge/recognizer-VGG--Face-purple)

《人脸检测与识别》的完整实现：摄像头实时检测 → 深度特征提取 → 与本地底库比对 → 屏幕标注身份，另附三组可复现的对比实验与评测脚本。

检测用自己训练的 **YOLOv8n**（WIDER FACE 微调），识别用 **DeepFace VGG-Face** 的 4096 维特征 + 余弦距离，传统方法用 **OpenCV Haar 级联** 作对照。

## 效果速览

![YOLOv8n 与 Haar 级联在同一视频帧上的检测对比](比较实验/02_YOLO与Haar对比/assets/cmp_video_frame.jpg)

| 任务 | 指标 | 本方案 | 传统 Haar |
| --- | --- | --- | --- |
| 人脸检测（WIDER FACE 验证集 3226 张） | 精确率 P / 召回率 R / mAP@0.5 | **0.825 / 0.570 / 0.640** | — |
| 检测对比（同批 1500 张、IoU≥0.5） | 精确率 / F1 / 单帧耗时 | **95.4% / 0.632 / 14.0 ms** | 62.2% / 0.247 / 46.3 ms |
| 人脸识别（ORL 10 人） | Top-1 准确率 / 陌生人误识率 | **100% / 0%** | — |
| 系统实时性（RTX 4060 Laptop） | 端到端帧率 | **28–35 FPS** | — |

> 识别 100% 是在 ORL 受控灰度正面照上得到的上限值，真实摄像头下会下降，原因见文末「已知限制」。

![不同人脸尺寸下的召回率分桶对比](比较实验/02_YOLO与Haar对比/assets/fig_bucket.png)

## 目录结构

```
Face_Detection_System/
├── main.py                  # 主程序：检测 + 识别 + 跟踪 + 界面（仅依赖此文件即可运行）
├── main_arcface.py          # 识别方法对比副本：ArcFace + 5 点对齐
├── 识别准确率.py             # 单文件跑完识别准确率，打印一张表（约 40 秒）
├── 识别准确率_对比.py        # VGG / ArcFace / ArcFace+对齐 三种方法对比
├── train.py                 # YOLOv8n 训练脚本（WIDER FACE）
├── opencv_haar_test.py      # Haar 级联基线
├── requirements.txt         # 依赖清单（版本已锁定）
├── weights/best.pt          # 训练好的检测权重（5.97 MB，mAP@0.5 = 0.640）
├── face_eval/               # 识别评测集：gallery(3张/人) / probe(7张/人) / stranger(30人)
├── 比较实验/                 # 三组对比实验的数据(json)、图表与 md 说明
│   ├── 00_训练效果/
│   ├── 01_YOLO参数对比/
│   ├── 02_YOLO与Haar对比/
│   └── 03_人脸识别准确率/
└── LICENSE                  # MIT
```

`dataset/`、`runs/`、`face_db/`、演示视频不进仓库（体积或隐私原因），获取方式见下文。

## 环境

- Windows 11 + Anaconda 虚拟环境，Python 3.10
- NVIDIA 显卡（本项目在 RTX 4060 Laptop 上测试；CPU 也能跑，约 14 FPS）

```bash
conda create -n machine_vision python=3.10 -y
conda activate machine_vision

# 1) torch / torchvision 必须走 PyTorch 源（PyPI 默认给的是 CPU 版）
pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 \
  --index-url https://download.pytorch.org/whl/cu126

# 2) 其余依赖走 PyPI
pip install -r requirements.txt
```

`torch` 装错成 CPU 版时，`ultralytics` 只打一行警告就退回 CPU，速度慢约 16 倍。CPU 机器请把上面两行改为不带 `+cu126` 的版本（见 `requirements.txt` 注释）。

## 快速开始

**1. 准备底库**（一个身份一个文件夹，文件夹名即显示的名字）：

```
face_db/
├── zhangsan/
│   ├── 01.jpg
│   └── 02.jpg
└── lisi/
    └── 01.jpg
```

每张照片各提取一个特征，识别时逐张比对取最近，**不做平均**——多角度照片取平均会得到一张"谁都不像"的中间脸。

**2. 运行系统**：

```bash
python main.py
```

首次运行会自动下载 VGG-Face 权重（约 553 MB）。按 `q` 退出。画面左上角显示 FPS，框上显示名字或 `Stranger(距离)`。

**3. 跑识别准确率**：

```bash
python 识别准确率.py
```

读取 `face_eval/gallery|probe|stranger`，打印各阈值下的 Top-1 准确率、拒识率与陌生人误识率。

**4. 跑检测对比**：

```bash
python 比较实验/code/detect_eval.py main    # 主对比表（WIDER val 抽样 1500 张）
python 比较实验/code/detect_eval.py sweep   # Haar / YOLO 参数扫描
python 比较实验/code/detect_eval.py light   # 光照鲁棒性
python 比较实验/code/detect_eval.py speed   # 视频上的速度对比
python 比较实验/code/yolo_params.py         # YOLO 自己的 conf / imgsz 对比（终端出表）
```

## 数据与复现

| 数据 | 来源 | 是否随仓库 |
| --- | --- | --- |
| 检测训练/验证集 | [WIDER FACE](http://shuoyang1213.me/WIDERFACE/)，YOLO 格式版（12880 / 3226 张） | 否，需自行下载放 `dataset/` |
| 识别评测集 | AT&T/ORL 人脸库（40 人 × 10 张，92×112 灰度） | 是，取前 10 人 + 30 个陌生人 |
| 底库 | 自采 | 否（含个人照片） |

训练命令：

```bash
python train.py      # 100 epochs, imgsz=640, batch=16
```

## 已知限制

- **召回率 57% 不代表模型差**：WIDER 验证集里 66.5% 的人脸面积不足整图 0.1%，640 输入下等效边长中位数只有 13 px；按尺寸分桶，大脸召回 95.7%。摄像头场景人脸占比大，实际体验远好于此。
- **识别受域差异影响**：手机自拍的暖光特写与笔记本摄像头的冷光半身照，同一人特征距离可达 0.4 以上。底库最好用同一个摄像头、相近距离拍摄。
- **单目 RGB 的先天短板**：没有深度与活体信息，比的是平面纹理，因此只适合演示级识别，不能用于支付级认证。
- 走动时运动模糊会让特征漂移，系统用「轨迹跟踪 + 每 10 帧重识别 + 清晰度门控 + 3 帧投票」缓解。

## 说明

检测模型基于 Ultralytics YOLOv8 在 WIDER FACE 上微调；识别特征来自 DeepFace 的 VGGFace 预训练权重。数据集版权归原作者所有，本项目仅用于个人学习使用。

> MIT 仅覆盖本仓库源码；YOLO / VGG-Face 预训练权重与 WIDER FACE / ORL 数据集为第三方资产，遵循各自许可，不包含在本项目许可证内。

## About

A real-time face detection & recognition pipeline: YOLOv8n (fine-tuned on WIDER FACE) for detection, DeepFace VGG-Face embeddings with cosine distance for recognition, and OpenCV Haar cascades as a baseline. Includes three reproducible comparison experiments (detection quality, YOLO parameter sweep, recognition accuracy) with raw JSON data and plots.
