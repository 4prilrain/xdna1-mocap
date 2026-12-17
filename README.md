# xdna1-mocap

面向 VRChat 的最小端到端动捕 / 面捕闭环：**AMD XDNA1 NPU 跑姿态 + CPU 跑 468 点面捕 → 骨架/表情 → 原生 VRChat OSC**。

这个仓库补的是前三个仓库之间的“最后一公里”，而不是重复造模型或协议轮子：

```
摄像头 (1280x720@30)
  ├─ YOLOv8n-pose head-cut XINT8 ── XDNA1 NPU (xdna1-pose) ── 2D COCO-17
  │     └─ trackers.py: 2.5D 骨架求解 ── /tracking/trackers/1..8/{position,rotation}
  │                                     └─ /tracking/trackers/head/rotation (yaw)
  └─ 由 COCO 头部关键点自动裁 ROI ── MediaPipe Face Mesh CPU FP32 (facemesh-xint8) ── 468 点
        └─ expressions.py: 468 → Unified Expressions 子集 → /tracking/face/v1 (102 字节 blob)
```

相关仓库：[xdna1-pose](https://github.com/4prilrain/xdna1-pose)（NPU 姿态后端）、[facemesh-xint8](https://github.com/4prilrain/facemesh-xint8)（468 点 CPU/量化与 NPU 不可行结论）、[vrc-osc-bridge](https://github.com/4prilrain/vrc-osc-bridge)（零依赖 OSC 编码与 102 键表）。

## 实测状态（Ryzen 7 7840HS，Windows 11，2026-12-17）

| 测试 | 结果 |
|---|---|
| 单元测试（合成关键点 + 真 UDP 回环，不需要模型/硬件） | **25/25 通过** |
| 离线 `bus.jpg`，NPU pose，`--dry-run` | NPU 加载 1.46 s，warmup 13.2 ms，单帧总耗时 23.3 ms；最强目标 `full_body`，8 个身体 tracker + head 全部生成；`meters_per_pixel=0.003471` |
| **实机摄像头 90 帧**（头肩近景，NPU pose + CPU FP32 面捕，20 帧中性校准） | 3.018 s，**29.82 fps**（受 30 fps 摄像头限制）；pose 100% 检出，face 70/90 帧（校准 20 帧跳过，检出帧 presence 均值 22.08）；中位耗时 pose 19.73 ms / face 5.90 ms / solve 0.07 ms / send 0.21 ms / 总计 25.98 ms |
| 实机帧模式与输出 | 当前头肩构图 → `mode=head_only`（不伪造身体 tracker）；head yaw 校准后末帧 -4.95° |
| 真 UDP 监听（`127.0.0.1:9500`） | 收到 **160 包** = 90 × `/tracking/trackers/head/rotation` + 70 × `/tracking/face/v1`；face blob 全部恰好 **102 字节**，可解码 |
| 真实全身图（`bus.jpg`） | 8 个身体 tracker（hip/chest/feet/knees/elbows）+ head 生成，位置按盒高比例换算 |
| VRChat 客户端内验证 | **尚未做**：本次测试期间 VRChat/Steam/SteamVR 均未运行，只验证到真实 UDP 包层 |

实机抓到过一次运动模糊帧（face presence 降到阈值边缘 11.1），提示：面捕对运动模糊、眼镜反光和强逆光敏感，后续需要跨帧确认和 presence 阈值/ROI 调优。

## 安装

需要 Python ≥ 3.10。推理环境按 `xdna1-pose` README 准备（`onnxruntime-vitisai` + VOE + 从 AMD 1.8.0 beta 提取的 Phoenix `xclbin`，本仓库不随附 xclbin 和 YOLO 权重）。

```powershell
# 四个仓库放在同一级目录
git clone https://github.com/4prilrain/xdna1-pose.git
git clone https://github.com/4prilrain/facemesh-xint8.git
git clone https://github.com/4prilrain/vrc-osc-bridge.git
git clone https://github.com/4prilrain/xdna1-mocap.git

pip install -e .\vrc-osc-bridge -e .\facemesh-xint8 -e .\xdna1-pose -e .\xdna1-mocap
```

不想安装也可以直接设 `PYTHONPATH`（见下方测试命令）。模型与 xclbin 获取方式：

- 姿态模型（AGPL-3.0 权重，不入库）：`python scripts\download_model.py`（在 `xdna1-pose` 仓内），SHA-256 `b69b2d87fe3518fdb767e351194cb9632b0b9d222e7c62f10b0751ab18d4557b`
- 人脸模型（Apache-2.0）：`facemesh-xint8\models\face_landmark_barracuda.onnx`
- xclbin：`xdna1-pose\scripts\check_xclbin.py` 检查，或从 AMD Ryzen AI 1.8.0 beta 安装器提取 Phoenix 4x4

## 运行

### 实机摄像头 → VRChat OSC

```powershell
python -m xdna1_mocap `
  --camera 0 --width 1280 --height 720 --fps 30 `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu `
  --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose `
  --face-model D:\RyzenAI-Test\models_face\face_landmark_barracuda.onnx `
  --face-provider cpu `
  --face-calib 20 `
  --osc-host 127.0.0.1 --osc-port 9000 `
  --out D:\RyzenAI-Test\live\mocap_live_preview.jpg
```

- `--face-calib 20`：前 20 个有效人脸帧用来校准中性脸（表情与 head yaw 零点），这 20 帧不发送 face blob；校准期间保持中性表情面对镜头约 0.7 秒。`0` 表示用内置默认中性值（不同脸型/眼镜可能偏差大）。
- 当前只有头肩入镜时自动进入 `head_only` 模式：只发 `/tracking/trackers/head/rotation`（VRChat 只用其 yaw 做跟踪空间对齐）和 face blob，不会伪造身体 tracker。
- 想测全身 FBT：后退到约 2–2.5 m，让头顶到脚完整入镜（人物框不碰画面边缘），肩/髋/膝/踝可见 → 自动进入 `full_body`，发送 1..8 号 tracker + head position/rotation + face blob。
- `--dry-run`：不开 UDP socket，只计算并输出 JSON 摘要。
- `--no-trackers` / `--no-face-blob`：分别关闭 tracker 或面捕输出。
- `--face-side 420 --face-center 640,420`：手动固定面部 ROI（自动 ROI 依赖 COCO 头部关键点；眼镜/远距离/遮挡时可手动覆盖）。
- `--smooth 0.5`：EMA 系数，1.0 关闭平滑。
- 按 Ctrl+C 结束；`--frames N` 或 `--duration 秒` 可限时跑。

### 离线单图 / 冒烟测试

```powershell
python -m xdna1_mocap --image D:\RyzenAI-Test\ref\xdna-repo\assets\bus.jpg `
  --pose-model ...\yolov8n-pose_cut_xint8.onnx --pose-provider npu `
  --xclbin ...\4x4_genuine.xclbin --cache-dir ...\cache_pose `
  --dry-run --out preview.jpg
```

### 本地抓包验证（不启动 VRChat）

```powershell
python scripts\osc_listen.py --port 9000 --seconds 5
```

会打印收到包数、地址计数、face blob 大小和最近一次非零表情值。也可以直接监听你的程序输出端口，不占用 VRChat 的 9000。

### VRChat 内验证步骤

1. VRChat 开启 OSC（默认输入端口 UDP 9000）。
2. 使用支持 Face Tracking / Unified Expressions 的头像（或开启 “Use All Tracking Keys”）；头像需要支持对应表情键才会显示。
3. 先运行 `osc_listen.py --port 9000 --seconds 5` 加 `--osc-port 9000` 跑程序，确认有 102 字节 face blob 和 tracker 包，再接 VRChat。
4. 全身模式需要开启 FBT/8 点 tracker（桌面端 OSC trackers 的自动中心/对齐以 VRChat 实际版本为准；本仓库未在客户端内实测，索引映射 1 hip / 2 chest / 3 left foot / 4 right foot / 5 left knee / 6 right knee / 7 left elbow / 8 right elbow 来自社区实现，建议用 VRChat “Tracker: System” 可视化核对）。

## 当前能力与限制

**能做：**

- XDNA1 NPU 姿态检测（YOLOv8n-pose，XINT8，head-cut 9 输出），~20 ms/帧；CPU 面捕 468 点，~6 ms/帧；总流水线 1280×720 下 30 fps 跑满摄像头。
- 2D COCO-17 → 2.5D 身体 tracker 位置：用 `user_height_m` 与人物框高度换算米制坐标，`+Y` 向上、`+X` 向右、以髋部为 X 原点、地面为 Y=0；髋/胸/双脚/双膝/可选双肘。
- 完整全身门控：肩/髋/膝/踝可见且人物框不贴边才发身体 tracker；否则回退 head-only，不发送坏数据。
- 468 点 → 16 个 Unified Expressions 键的几何启发式映射：`EyeClosed/EyeWide/BrowInnerUp/BrowOuterUp/BrowLowerer/JawOpen/MouthClosed/MouthCornerPull/MouthFrown`（左/右）；其余 86 键补 0 占位，凑满 102 字节。
- 真实 UDP OSC 输出，head yaw 与中性表情支持校准。

**还不能：**

- **不是 3D 动捕**：单目 2.5D 基线所有 tracker 的 Z=0，身体旋转全为 0，只适合画面平面内的左右/上下/蹲起/抬手；前后迈步、转身、精细 3D 姿态需要单目 3D lifter（如 MotionBERT/RTMPose3D/HMR 类）或多相机。
- 身体位置没有滤波，关键点抖动会直接传到 tracker；脸部表情只有 EMA 平滑。
- 面捕只覆盖 16 键，没有 EyeLook 眼动、Cheek、LipFunnel/Pucker、Tongue、Jaw 左右/前后；眼镜反光、强逆光、运动模糊会降低 presence 或让表情漂移；面捕仍走 CPU FP32（`facemesh-xint8` 已实测 XDNA1 NPU 误差 30.77 px 不可用）。
- 全身 `full_body` 只在 `bus.jpg` 离线图和合成测试上验证，**没有在真实摄像头全身构图下实测**；VRChat 客户端内也尚未实测。
- 单人物（取最高分检测）；姿态阈值默认 0.35；不处理多人切换。

## 开发与测试

```powershell
$root = "C:\Users\1\Doubao\chats\2026-12-16\new-chat-1"
$env:PYTHONPATH = "$root\xdna1-mocap\src;$root\xdna1-pose;$root\facemesh-xint8;$root\vrc-osc-bridge\src"
python -m unittest discover -s tests -v
```

25 个测试覆盖：几何表情映射（中性、单眼闭合、睁大、张嘴、微笑/皱眉、抬眉/压眉）、head yaw、全身/半身门控与米制坐标换算、OSC tracker/head/face 消息发送、校准帧门控、人脸丢失复位、EMA 平滑、真实 UDP 回环解码。

## 目录

```
src/xdna1_mocap/
  __main__.py      CLI：摄像头/离线图 → 流水线 → OSC，JSON 摘要 + 预览图
  pipeline.py      单帧编排：pose/face ROI、校准、平滑、OSC 发送、标注
  expressions.py   468 landmarks → Unified Expressions 子集 + head yaw
  trackers.py      COCO-17 → VRChat 8 点 tracker 位置求解与全身门控
scripts/osc_listen.py   本地 OSC 抓包/解码探针
tests/                   25 个离线单元测试 + UDP 回环
```

## 许可

代码 Apache-2.0。模型权重不随本仓库分发：`face_landmark_barracuda.onnx` 来自 `keijiro/FaceLandmarkBarracuda`（Apache-2.0，见 `facemesh-xint8` 仓库的 NOTICE）；`yolov8n-pose` 权重来自 `jdominick05/ignite-xdna`（AGPL-3.0），由 `xdna1-pose` 的下载脚本获取；AMD xclbin 不在任何仓库内分发。