# xdna1-mocap

面向 VRChat 的最小端到端动捕 / 面捕闭环：**AMD XDNA1 NPU 跑姿态 + CPU 跑 468 点面捕 → 骨架/表情 → 原生 VRChat OSC**。

项目定位：**只补现有模型与 VRChat 协议之间的空白**（XDNA1 NPU-first 异构调度/回退、单目 3D→OSC tracker 工程层、可复现的 XDNA1 精度/延迟边界），不重做姿态/面捕模型、通用动捕软件或 VRCFaceTracking 表情体系；边界清单与路线图见 [docs/ROADMAP.md](docs/ROADMAP.md)。

这个仓库补的是前三个仓库之间的“最后一公里”，而不是重复造模型或协议轮子：

```
摄像头 (1280x720@30)
  ├─ YOLOv8n-pose head-cut XINT8 ── XDNA1 NPU (xdna1-pose) ── 2D COCO-17
  │     ├─ 默认：trackers.py 2.5D 骨架求解 ── /tracking/trackers/1..8/{position,rotation}
  │     └─ 可选 3D：InstantHMR (CPU) ── pose3d.py ── 3D 位置+旋转、foot lock、原点/地面锚定
  │                                     └─ /tracking/trackers/head/{position,rotation}
  └─ 由 COCO 头部关键点自动裁 ROI ── MediaPipe Face Mesh CPU FP32 (facemesh-xint8) ── 468 点
        └─ expressions.py: 468 → Unified Expressions 子集 → /tracking/face/v1 (102 字节 blob)
```

相关仓库：[xdna1-pose](https://github.com/4prilrain/xdna1-pose)（NPU 姿态后端）、[facemesh-xint8](https://github.com/4prilrain/facemesh-xint8)（468 点 CPU/量化与 NPU 不可行结论）、[vrc-osc-bridge](https://github.com/4prilrain/vrc-osc-bridge)（零依赖 OSC 编码与 102 键表）。

## 实测状态（Ryzen 7 7840HS，Windows 11，2026-12-17）

| 测试 | 结果 |
|---|---|
| 单元测试（合成关键点 + 真 UDP 回环，不需要模型/硬件） | **46/46 通过** |
| 离线 `bus.jpg`，NPU pose，`--dry-run` | NPU 加载 1.46 s，warmup 13.2 ms，单帧总耗时 23.3 ms；最强目标 `full_body`，8 个身体 tracker + head 全部生成；`meters_per_pixel=0.003471` |
| **实机摄像头 90 帧**（头肩近景，NPU pose + CPU FP32 面捕，20 帧中性校准） | 3.018 s，**29.82 fps**（受 30 fps 摄像头限制）；pose 100% 检出，face 70/90 帧（校准 20 帧跳过，检出帧 presence 均值 22.08）；中位耗时 pose 19.73 ms / face 5.90 ms / solve 0.07 ms / send 0.21 ms / 总计 25.98 ms |
| 实机帧模式与输出 | 当前头肩构图 → `mode=head_only`（不伪造身体 tracker）；head yaw 校准后末帧 -4.95° |
| 真 UDP 监听（`127.0.0.1:9500`） | 收到 **160 包** = 90 × `/tracking/trackers/head/rotation` + 70 × `/tracking/face/v1`；face blob 全部恰好 **102 字节**，可解码 |
| 真实全身图（`bus.jpg`） | 8 个身体 tracker（hip/chest/feet/knees/elbows）+ head 生成，位置按盒高比例换算 |
| **公开视频全身验证（2.5D）**（Wikimedia Commons 固定机位全身视频，1280×720@25fps，526 帧，`--body-calib 60 --smooth 1 --no-face`） | **34.13 fps** 吞吐（含解码与写标注视频）；pose 100% 检出、均值 0.9316；校准 60 帧后 **466 帧 `full_body`**，8 个身体 tracker 覆盖率 100%；hip Y 0.44–1.09 m（站立 ~1.0 m、深蹲 0.53 m），hip X 不再钉死为 0；详见 [docs/VIDEO_VERIFICATION.md](docs/VIDEO_VERIFICATION.md) |
| **公开视频 3D 验证（Adowa 舞蹈，1920×1080@25fps，929 帧，`--pose3d-model ... --pose3d-provider cpu --smooth 0.6`）** | **13.85 fps**（67.07 s）；929/929 帧 `full_body_3d`，8 身体 tracker + head position/rotation 覆盖率 100%；含转身/背对（hip yaw 覆盖 −180°…+180°）与机位移动；pose 中位 18.3 ms、pose3d（InstantHMR CPU FP32）48.3 ms、total 68.5 ms；主角筛选修复后抽帧 16/16 均锁定舞者；详见 [docs/VIDEO_VERIFICATION.md](docs/VIDEO_VERIFICATION.md) |
| **NPU/CPU 重叠调度（2026-12-18，`--overlap-npu`）** | 同一 Adowa 视频、同一 NPU pose + NPU FaceMesh + CPU InstantHMR 配置 120 帧 A/B：串行 **11.73 fps / 81.6 ms** → 重叠 **18.19 fps / 51.1 ms（1.55×）**；输出范围与表情逐项一致。全片 929 帧 **18.31 fps / 50.73 s**，**929/929 `full_body_3d`**；详见 [docs/data/npu_overlap_summary.json](docs/data/npu_overlap_summary.json) |
| **摄像头实时重叠调度（2026-12-18，1280×720@30，100 帧，头肩构图）** | 强制加载 InstantHMR 仅测调度：串行 **10.91 fps** → 重叠 **17.33 fps（1.59×）**，pose/face 均 NPU 无回退；不加载 3D 的真实 `head_only` 运行：**28.96 fps**（受摄像头 30 fps 上限）、100/100 `head_only`、face 校准 20/20；详情见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) §4.5.5 |
| 公开视频 3D 失败样本（空手道远摄 640×480） | 人物框仅 43×108–70×169 px 时 InstantHMR `cam_trans` 发散（z 7.7–12.5 m、x ±3.5 m），**小目标不可用**；3D 模式需要人物像素高度足够（Adowa 有效样本约 500–700 px） |
| 3D NPU 备选评估（2026-12） | InstantHMR 默认权重：静态 FP32 是 CPU fallback；默认 Quark XINT8 标准化 16 帧重测相对骨架 0.1289 m / 根平移差 0.903 m / `joints_cam` 绝对误差 0.931 m（早期 8 帧为 0.707 m），不可用；XINT8 NPU 编译 18+ 分钟无有效 xmodel。`instanthmr_medium-commercial`：CPU FP32 网络 34.3 ms + mhr-body 9.2 ms（顺序 50.2 ms），相对默认骨架误差 0.1274 m，但 XINT8 相对骨架 0.5746 m 不可用。RTMW3D-X：CPU FP32 128.1 ms/帧；5 个 XINT8 变体 body-17 2D 误差 76–117 crop px 不可用；补 `Clip` max 后 VitisAI 编译出 152.6 MB xmodel / 9 子图，但运行 DPU timeout 30 s。**3D NPU 仍未跑通**，完整数据见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) |
| 实机摄像头全身 FBT | 尚未做（本机摄像头只有头肩构图；用户不方便后退到 2–2.5 m，改用公开视频验证） |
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
  --body-calib 60 `
  --osc-host 127.0.0.1 --osc-port 9000 `
  --out D:\RyzenAI-Test\live\mocap_live_preview.jpg
```

- `--face-calib 20`：前 20 个有效人脸帧用来校准中性脸（表情与 head yaw 零点），这 20 帧不发送 face blob；校准期间保持中性表情面对镜头约 0.7 秒。`0` 表示用内置默认中性值（不同脸型/眼镜可能偏差大）。
- 当前只有头肩入镜时自动进入 `head_only` 模式：只发 `/tracking/trackers/head/rotation`（VRChat 只用其 yaw 做跟踪空间对齐）和 face blob，不会伪造身体 tracker。
- 想测全身 FBT：后退到约 2–2.5 m，让头顶到脚完整入镜（人物框不碰画面边缘），肩/髋/膝/踝可见 → 自动进入 `full_body`，发送 1..8 号 tracker + head position/rotation + face blob。**强烈建议同时加 `--body-calib 60`**：前 60 个全身帧（约 2 秒）保持全身入镜、尽量自然站立，程序取躯干像素长度的 90 分位数标定 `meters_per_pixel`，并用踝部中位数冻结地面线与画面中心 X 原点；校准期间只发 head rotation、不发身体 tracker。不加时退回每帧人物框高度换算，深蹲/举臂时尺度会随框高剧烈变化（实测会漂移 2 倍以上）。
- 相机与人的距离固定后标定只做一次；若移动机位、换人（`--user-height` 改变）或明显前后走，需要重启重新标定。
- `--dry-run`：不开 UDP socket，只计算并输出 JSON 摘要。
- `--no-trackers` / `--no-face-blob`：分别关闭 tracker 或面捕输出。
- `--face-side 420 --face-center 640,420`：手动固定面部 ROI（自动 ROI 依赖 COCO 头部关键点；眼镜/远距离/遮挡时可手动覆盖）。

### NPU-first 与自动回退（`auto`）

三个推理组件均支持 `auto`：先尝试 NPU，任何构造/编译/运行异常都会打印原因并自动回退 CPU，结果 JSON 的 `pose` / `face` / `pose3d` 段记录 `requested_provider`、实际 `provider` 与 `fallback_reason`。

| 参数 | NPU 可用条件 | 回退行为 |
|---|---|---|
| `--pose-provider auto` | 有 xclbin/驱动且模型能编译 | 异常时自动 CPU；YOLOv8n-pose NPU 11.6 ms 优于 CPU XINT8 42.5 ms |
| `--face-provider auto` | 仅当模型名含 `preluconv`（`face_landmark_preluconv_xint8.onnx`） | 原版 PReLU 模型直接 CPU（NPU 误差 30.77 px）；preluconv NPU 13.8 ms、6.51 px，失败自动 CPU |
| `--pose3d-provider auto` | InstantHMR 无可用 NPU 路径 | 直接 CPU FP32 并写入 `fallback_reason`，不做无效编译 |

背景与量化实测见 [docs/NPU_FIRST_POLICY.md](docs/NPU_FIRST_POLICY.md)、[docs/data/blazepose_npu_summary.json](docs/data/blazepose_npu_summary.json) 与 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) §4.5.4。面捕追求更快/更准时仍建议 `--face-provider cpu` + 原版模型。

### NPU/CPU 重叠调度（`--overlap-npu`）

加 `--overlap-npu` 后，worker 线程为下一帧预取 NPU 前端（pose + face detect），主线程并行执行当前帧 CPU 3D（InstantHMR）、solver 与 OSC；帧序严格一一对应，不会跳帧或乱序。它只改变调度，不改变任何模型输出（实测 120 帧 tracker 位置/旋转范围与末帧表情逐项一致）。在 7840HS 上 Adowa 120 帧同配置从 11.73 fps 提升到 18.19 fps（1.55×）；想最大化 NPU 占比可同时指定 `--face-model ...\face_landmark_preluconv_xint8.onnx --face-provider npu`（face 推理在 worker 内被 CPU 3D 隐藏；求最低延迟仍可用 CPU 原版面捕）。
- `--smooth 0.5`：EMA 系数，1.0 关闭平滑。
- 按 Ctrl+C 结束；`--frames N` 或 `--duration 秒` 可限时跑。

### 离线公开视频验证（无需本人退后）

```powershell
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\kettlebell_waiters_squat.webm `
  --pose-model ...\yolov8n-pose_cut_xint8.onnx --pose-provider npu `
  --xclbin ...\4x4_genuine.xclbin --cache-dir ...\cache_pose `
  --body-calib 60 --no-face --no-face-blob --smooth 1 `
  --dry-run --frames 0 `
  --out-video out_annotated.mp4 --out last_frame.jpg
```

- `--video`：读取离线视频（webm/mp4 等 OpenCV 可解码格式），`--frames 0` 表示处理全部帧；`--out-video` 写出标注视频，`--out` 写出末帧预览图。
- 摘要 JSON 新增 `tracker_modes`、`tracker_coverage`、`tracker_position_ranges`、`tracker_rotation_ranges`、`body_calibration_progress` 和 `body_geometry`，用于核对每帧模式、各 tracker 覆盖率、米制坐标与旋转范围。
- 公开测试视频来源、许可（CC BY-SA 4.0，Wikimedia Commons，作者 Cavemantraining）、帧数差异（容器 552 帧 / OpenCV 实解 526 帧）、首轮暴露的问题与修复前后数据见 [docs/VIDEO_VERIFICATION.md](docs/VIDEO_VERIFICATION.md)。测试视频本身不随仓库分发。

### 3D trackers（实验，InstantHMR CPU）

给 `python -m xdna1_mocap` 增加 `--pose3d-model <instanthmr_fp32_static.onnx>` 即进入 3D 模式（替代默认 2.5D 求解）：由 2D 检测框裁 224×224 送入 InstantHMR，输出 MHR70 3D 关节 → 8 个 VRChat tracker 的 3D 位置 + 旋转（含 yaw 转身）、head 位置/旋转；根节点做低通与异常跳变门控，骨架以局部骨架最低脚踝为地面（`y=0`），初始 12 帧中位水平位置锚定 play-space 原点。3D 模式不需要 `--body-calib`。

```powershell
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\adowa_dance_01.webm `
  --pose-model ...\yolov8n-pose_cut_xint8.onnx --pose-provider npu `
  --xclbin ...\4x4_genuine.xclbin --cache-dir ...\cache_pose `
  --pose3d-model D:\RyzenAI-Test\ref\models3d\instanthmr_fp32_static.onnx `
  --pose3d-provider cpu --no-face --no-face-blob --smooth 0.6 `
  --dry-run --frames 0
```

模型准备（本地离线转换，不随仓库分发）：Hugging Face `momolesang/InstantHMR` 的 `instanthmr.onnx`（FP16，输入 `image [1,3,224,224]` + `cliff_cond [1,3]`）→ 静态 FP32 ONNX。**默认权重许可是 CC BY-NC 4.0（仅非商用开源）**；商用变体为 `instanthmr-medium-commercial.onnx`（官方代码 Apache-2.0，权重 SAM License，PA-MPJPE 72.2 mm，低于默认 48.8 mm）。模型目前只在 CPU 上可用：本机实测静态 FP32 的 VitisAI 编译产物全部 `NO DPU Subgraph Create!`，实际是 CPU fallback；标准 16 帧重测 Quark XINT8 相对骨架误差 0.1289 m、根平移差 0.903 m（默认权重；`joints_cam` 绝对误差 0.931 m，早期 8 帧台架为 0.707 m），medium-commercial 0.5746 m；RTMW3D-X 的 XINT8 body-17 2D 误差 76–117 crop px 且 NPU DPU timeout；详见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) 与 [docs/VIDEO_VERIFICATION.md](docs/VIDEO_VERIFICATION.md)。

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

**默认 2.5D 能做的：**

- XDNA1 NPU 姿态检测（YOLOv8n-pose，XINT8，head-cut 9 输出），~20 ms/帧；CPU 面捕 468 点，~6 ms/帧；总流水线 1280×720 下 30 fps 跑满摄像头。
- 2D COCO-17 → 2.5D 身体 tracker 位置：`--body-calib` 标定后使用固定 `meters_per_pixel`、冻结地面线与画面中心水平原点，`+Y` 向上、`+X` 向右、地面为 Y=0；髋/胸/双脚/双膝/可选双肘。未标定时退回 `user_height_m` / 人物框高度逐帧换算（仅建议单图或临时测试）。
- 完整全身门控：肩/髋/膝/踝可见且人物框不贴边才发身体 tracker；否则回退 head-only，不发送坏数据。
- 468 点 → 16 个 Unified Expressions 键的几何启发式映射：`EyeClosed/EyeWide/BrowInnerUp/BrowOuterUp/BrowLowerer/JawOpen/MouthClosed/MouthCornerPull/MouthFrown`（左/右）；其余 86 键补 0 占位，凑满 102 字节。
- 真实 UDP OSC 输出，head yaw 与中性表情支持校准。

**实验 3D 模式（`--pose3d-model`）能做的：**

- 单目 3D 人体重建（InstantHMR MHR70）→ 8 个 tracker 的 3D 位置 + 关节/根节点旋转（`hip/chest` 输出 yaw、pitch、roll；双脚输出旋转并带 foot lock；膝盖/肘部 tracker 位置独立、旋转暂复用 hip/chest 朝向），支持转身/背对（公开视频验证 hip yaw 覆盖 ±180°）、前后走（相对 play-space 位移）和蹲起。
- 每帧以局部骨架最低脚踝重建地面 `y=0`，初始 12 帧水平中位锚定原点；根节点低通（`alpha=0.4`）与异常跳变门控（单帧位移 >0.25 m、距离 >1.0 m 保持并在 10 帧后重捕获）；运动学平滑与单帧角速度限幅。
- 多人/围观场景的“主角”筛选：置信度、下三分之一位置（脚在画面下部）、画面水平中心、框大小、贴边/顶边裁剪惩罚，配合连续性门控和 5 帧丢失保持，避免短时漏检跳到背景人群。

**还不能：**

- **默认仍是 2.5D**：不加 `--pose3d-model` 时 Z=0、身体旋转为 0，只适合画面平面内的左右/上下/蹲起/抬手；固定 `--body-calib` 假设机位、距离不变。
- **3D 目前只在 CPU 跑**（InstantHMR FP32，约 48 ms/帧，整链路 13.85 fps @1080p）：XDNA1 NPU 路线尚未打通；默认权重 XINT8 相对骨架 0.1289 m / 根平移差 0.903 m / `joints_cam` 0.931 m；可商用的 `instanthmr_medium-commercial` FP32 网络 34.3 ms + mhr-body 9.2 ms（顺序 50.2 ms）、相对默认骨架误差 0.1274 m，但 XINT8 相对骨架 0.5746 m；RTMW3D-X 的 XINT8 body-17 2D 误差 76–117 crop px 且 NPU 运行 DPU timeout，均未达切换标准。3D 模式下膝盖/肘部旋转为占位（复用 hip/chest），脚部旋转范围较小，精细肢体扭转未验证。
- **3D 绝对尺度/深度会漂移**：Adowa 全片（手持机位+舞者前移）hip z 漂到 −0.63…3.27 m，属于相对运动估计而非卷尺精度；远距离小目标（人物框高 <~200 px）HMR 会发散，3D 模式应保证全身像素高度充足。
- 身体位置仅根节点有滤波，关键点抖动仍会传到部分 tracker；脸部表情只有 EMA 平滑。
- 面捕只覆盖 16 键，没有 EyeLook 眼动、Cheek、LipFunnel/Pucker、Tongue、Jaw 左右/前后；眼镜反光、强逆光、运动模糊会降低 presence 或让表情漂移；面捕仍走 CPU FP32（`facemesh-xint8` 已实测 XDNA1 NPU 误差 30.77 px 不可用）。
- 全身 `full_body` 已在公开视频上验证，但**没有在实机摄像头全身构图下实测**（本机摄像头只能头肩入镜）；VRChat 客户端内也尚未实测。
- 姿态阈值默认 0.35；极端遮挡、多人进出画时主角筛选仍需调参（可用 `PipelineConfig` 的 `subject_center_sigma` / `subject_min_bottom` / `subject_hold_frames` 调整）。

## 开发与测试

```powershell
$root = "C:\Users\1\Doubao\chats\2026-12-16\new-chat-1"
$env:PYTHONPATH = "$root\xdna1-mocap\src;$root\xdna1-pose;$root\facemesh-xint8;$root\vrc-osc-bridge\src"
python -m unittest discover -s tests -v
```

46 个测试覆盖：几何表情映射（中性、单眼闭合、睁大、张嘴、微笑/皱眉、抬眉/压眉）、head yaw、全身/半身门控与米制坐标换算、水平运动保留（固定画面中心原点）、固定几何覆盖、`BodyCalibrator`（p90 躯干标定、过滤残缺身体）、OSC tracker/head/face 消息发送、校准帧门控、身体校准门控、人脸丢失复位、EMA 平滑、真实 UDP 回环解码、CLI 的 NPU-first/CPU 自动回退、重叠调度 `observe_frame`/`process_frame` 等价性；以及 3D 链路：InstantHMR 预处理/裁剪、面向相机的 identity 与脚底地面锚定、yaw 旋转与深度平移、foot lock 与抬脚释放、单帧翻转限速、根节点异常保持/重捕获、主角筛选与短时丢失保持、3D 流水线 OSC 输出与摘要统计。

## 目录

```
src/xdna1_mocap/
  __main__.py      CLI：摄像头/离线视频/离线图 → 流水线 → OSC，JSON 摘要 + 预览图/标注视频
  pipeline.py      单帧编排：pose/face ROI、身体与面部校准、主角筛选、平滑、OSC 发送、标注
  pose3d.py        InstantHMR 预处理/推理、MHR70 → 8 点 3D tracker + head（位置/旋转/foot lock/锚定/滤波）
  expressions.py   468 landmarks → Unified Expressions 子集 + head yaw
  trackers.py      COCO-17 → VRChat 8 点 tracker 位置求解、全身门控与 BodyCalibrator
scripts/osc_listen.py   本地 OSC 抓包/解码探针
docs/EXPERIMENT_REPORT.md   论文素材报告：完整数据、对比、图表、复现命令与有效性威胁
docs/data/                  机器可读汇总数据（Adowa trace/summary、Kettlebell summary、InstantHMR/RTMW3D 量化汇总）
docs/figures/               论文级图表与 generate_figures.py
docs/VIDEO_VERIFICATION.md  公开视频验证方法、许可、数据与局限（2.5D / 3D / NPU 评估）
tests/                   40 个离线单元测试 + UDP 回环
```

## 许可

代码 Apache-2.0。模型权重不随本仓库分发：`face_landmark_barracuda.onnx` 来自 `keijiro/FaceLandmarkBarracuda`（Apache-2.0，见 `facemesh-xint8` 仓库的 NOTICE）；`yolov8n-pose` 权重来自 `jdominick05/ignite-xdna`（AGPL-3.0），由 `xdna1-pose` 的下载脚本获取；InstantHMR 默认权重为 **CC BY-NC 4.0（仅非商用）**，商用请改用 Apache-2.0 的 `instanthmr_medium_commercial`；AMD xclbin 不在任何仓库内分发。