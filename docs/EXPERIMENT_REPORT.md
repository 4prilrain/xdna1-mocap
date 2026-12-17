# 面向 VRChat 的 XDNA1 异构动捕/面捕系统：系统设计、公开视频验证与 3D NPU 评估报告

**版本**：v1.1（2026-12-18）  
**对应仓库**：`xdna1-mocap`（commit `bd4090d` + 本次重叠调度提交）  
**配套文件**：`docs/ROADMAP.md`（定位/边界/路线图）、`docs/VIDEO_VERIFICATION.md`（验证日志）、`docs/data/`（机器可读汇总数据）、`docs/figures/`（图表与绘图脚本）  
**关键词**：XDNA1；Ryzen AI；NPU；VRChat；全身动捕；面部捕捉；InstantHMR；RTMW3D；XINT8 量化

---

## 摘要

本文记录了一套面向 VRChat 的低成本异构动作捕捉与面部捕捉系统，目标是在 Ryzen 7 7840HS 上尽量用 XDNA1 NPU 承担姿态推理、避免与 VRChat 争抢 GPU。系统由公开模型与自研适配层组成：YOLOv8n-pose（XINT8）在 NPU 上完成 2D 人体检测；2.5D 固定机位求解器与 3D InstantHMR 求解器分别提供 8 个身体 tracker + head 的 VRChat OSC tracker 输出；MediaPipe Face Mesh 468 点配合几何映射输出 16 个 Unified Expressions 输入。

本文汇总了 2026-12-17/18 全部实测：NPU 微基准（SESR、YOLOv8n-pose）、实机摄像头（1280×720@30fps）动捕与面捕、526 帧与 929 帧公开视频验证，3 个 3D 模型（InstantHMR 默认权重、InstantHMR medium-commercial、RTMW3D-X）的 CPU FP32 / Quark XINT8 / VitisAI NPU 评估，以及后续 NPU-first 专项（FaceMesh PReLU 重写、MiDaS-Small 深度、BlazePose GHUM 3D 的 per-tensor/per-channel/权重裁剪/残差拆分/分组拆分量化，和 CLI 自动回退封装）。主要结论如下：

1. **XDNA1 NPU 可稳定承担 2D CNN 姿态检测**：YOLOv8n-pose 纯推理 11.60 ms（随机输入，50 次均值），相对 CPU XINT8 42.51 ms 加速 3.66×；真实摄像头 100 帧连续测试端到端 29.8 fps（摄像头 30 fps 上限），100% 检出。
2. **2.5D 固定机位方案可作为基线，但不满足 VRChat 转身/距离变化需求**：Kettlebell 视频 526 帧 34.13 fps，`full_body` 466 帧，标定后髋高随站立（≈1.0 m）到深蹲（0.53 m）合理变化；但 Z 恒为 0、身体旋转恒为 0，仅适用于固定机位。
3. **3D 主线已可用，但 3D 推理在 CPU 上，且 NPU 前端可与 CPU 3D 重叠调度**：InstantHMR（CPU FP32）在 Adowa 929 帧（1080p，含转身、背对与手持机位变化）上 929/929 帧为 `full_body_3d`，串行 13.85 fps（单帧中位 pose 18.34 ms + solve 50.23 ms（其中 pose3d 48.26 ms）= total 68.51 ms）；加入 `--overlap-npu` 后 worker 线程预取下一帧 NPU pose/face，主线程并行跑当前帧 CPU 3D，同配置 120 帧 A/B 从 11.73 fps 提升到 **18.19 fps（1.55×）**，全片 929 帧为 **18.31 fps / 50.73 s**（输出范围与表情逐项一致）。当前整链路为 **NPU 2D + NPU 面捕（可选）+ CPU 3D**，VRChat 仍可使用 GPU；项目定位只补 NPU-first 调度、单目 3D→OSC 工程层与 XDNA1 失败边界，不重做模型或通用动捕软件（见 `docs/ROADMAP.md`）。
4. **XDNA1 上的 3D NPU 路线未打通，且 BlazePose 纯 CNN 3D 同样失败**：默认 InstantHMR XINT8 相对骨架误差 0.1289 m、相机平移差 0.903 m、`joints_cam` 绝对误差 0.931 m，且旧版 XINT8 NPU 编译 18+ 分钟无有效 xmodel；medium-commercial XINT8 相对骨架误差 0.5746 m、平移差 2.809 m；RTMW3D-X XINT8 所有 5 种量化变体 body-17 的 2D 误差均在 76–117 crop px，NPU 编译虽在补齐 3 个 `Clip` 节点后成功生成 152.6 MB xmodel（9 个 IPU 子图），但运行在首个 DPU 子图 30 s 超时（`ERT_CMD_STATE_ERR`）。BlazePose GHUM full 的 NPU 兼容 per-tensor XINT8 达 50.70 px / 0.783 m，per-channel 权重在 NPU 上被拒绝或运行错误；仅 per-tensor 激活量化即造成 7.8–8.1 px / 0.16–0.22 m。FaceMesh 经 PReLU 重写后 NPU 可跑（6.51 px、13.81 ms）但仍比 CPU FP32（2.26 ms）慢约 6×；MiDaS-Small 深度 NPU 18.36 ms 可跑但未接 3D lifting。CLI 已统一支持 `auto` NPU-first 与异常自动回退 CPU。

---

## 1. 引言

### 1.1 问题与动机

VRChat 的全身追踪（FBT）与面部追踪（FT）通常依赖 SteamVR Tracker、VRCFaceTracking 或 GPU 推理程序。对本文目标设备（Ryzen 7 7840HS 笔记本，Radeon 780M 核显）而言，VRChat 本身会占用 GPU；而 XDNA1 NPU（10 TOPS INT8）在运行 VRChat 时基本闲置。自然的问题是：**能否把摄像头动捕/面捕尽量卸载到 NPU，且不重复发明成熟的开源模型？**

前期社区调查结论是：直接支持 XDNA1 的 VRChat 动捕开源项目很少，主流方案（如 CPU/GPU 的 2D/3D 姿态与面部追踪）未针对 AMD XDNA1 适配；可行的工程路径是复用成熟 ONNX 模型（YOLOv8-pose、InstantHMR、MediaPipe Face Mesh、RTMW3D 等），自行完成量化、NPU 适配、3D 求解和 VRChat OSC 桥接。

### 1.2 主要贡献

1. **可运行的 XDNA1 异构流水线**：YOLOv8n-pose XINT8 在 XDNA1 NPU 上运行，3D 由 InstantHMR CPU FP32 承担，面部由 Face Mesh CPU/NPU 承担；`observe_frame()` + `--overlap-npu` 将 NPU 前端与 CPU 3D 后端做两阶段重叠调度；全部通过 VRChat OSC Tracker 协议输出。
2. **两个公开视频验证协议**：固定机位 2.5D 协议（Kettlebell，含尺度标定消融）与可转身/背对/机位变化的 3D 协议（Adowa，主验证；Karate Hean Sandan，远距离负样本）。
3. **完整的 3D NPU 评估**：对 InstantHMR 默认权重、InstantHMR medium-commercial（v1.1）、RTMW3D-X 做了 CPU FP32、Quark XINT8、VitisAI EP 的精度-延迟-工具链评估，并记录可复现的失败模式（PReLU/Expand 切图、`Clip` 缺省 max、152 MB xmodel DPU timeout、SimCC logits 量化崩溃）。
4. **可复现工程资产**：4 个公开 GitHub 仓库（`xdna1-pose`、`facemesh-xint8`、`vrc-osc-bridge`、`xdna1-mocap`），46 个单元测试，机器可读汇总数据与 5 张论文级图表；CLI 的 `--pose/face/pose3d-provider auto` 提供 NPU 优先、异常自动回退 CPU，并在摘要 JSON 记录实际 provider 与回退原因；`docs/ROADMAP.md` 明确“只补空白、不重复造轮子”的项目边界。

---

## 2. 系统设计与方法

### 2.1 实验环境

**表 2-1 硬件与软件环境**

| 项目 | 配置 |
|---|---|
| 设备 | 笔记本（LAPTOP-L7B467KE），16 GB 内存（可用 15.2 GB） |
| CPU | AMD Ryzen 7 7840HS（Zen 4，8 核 16 线程） |
| iGPU | AMD Radeon 780M（本工作未用于推理） |
| NPU | AMD XDNA1（Phoenix/Hawk Point，10 TOPS INT8），`4x4_genuine.xclbin` |
| xclbin | 4,149,726 B，SHA-256 `d3b5e845b05f91beb90555b6f50ca542e05f69379f3fd9ab15246ad344c469fe` |
| 操作系统 | Windows 11 家庭版 中文版 10.0.26200 |
| 推理环境 | Python 3.12.10；onnxruntime-vitisai 1.30.0 + voe 1.9.0；onnx 1.23.2；OpenCV 5.1.0；NumPy 2.5.5 |
| 量化环境 | Python 3.12.10；AMD Quark 0.11；onnxruntime 1.32.0；onnx 1.19.0 |
| 摄像头 | Integrated Camera，1280×720@30fps，DirectShow |

VitisAI EP 关键选项：`target=X1`、`xlnx_enable_py3_round=0`、`xclbin=4x4_genuine.xclbin`、`enable_cache_file_io_in_mem=0`。首次加载时编译并缓存 xmodel，后续热加载。

### 2.2 总体架构

![图 1 系统总体架构](figures/fig1_pipeline.png)

系统分为三条支路，共享同一帧输入：

- **2D 姿态支路（NPU）**：YOLOv8n-pose（640×640，head-cut，XINT8）→ 17 个 COCO 关键点、检测框、置信度。
- **2.5D 基线支路（CPU）**：`BodyCalibrator` 标定尺度/地面/水平原点 → 8 tracker 位置（Z=0，无身体旋转）；保留用于固定机位对照。
- **3D 主支路（CPU）**：InstantHMR（224×224，70 点 MHR）→ `Pose3DSolver` → 8 个身体 tracker（位置+旋转）+ head（位置+旋转）。
- **面部支路（CPU）**：MediaPipe Face Mesh 468 点 → 16 个 Unified Expressions 参数；OSC 引擎将 tracker 与表情参数发送给 VRChat。

### 2.3 2D 姿态检测（YOLOv8n-pose，XDNA1 NPU）

模型来源为 `jdominick05/ignite-xdna` 的 `yolov8n-pose_cut_xint8.onnx`（3,662,512 B，SHA-256 `b69b2d87...d18d4557b`）：去掉后处理 decode 尾，保留 9 个 raw head，静态 batch=1，输入 RGB/255（Q 节点 scale=1/128，zp=128）。预处理为 1280×720 → letterbox 640×640；后处理为 DFL 解码 + NMS。NPU 编译缓存约 34 s，热加载 session 0.71 s，首帧 14 ms。

### 2.4 2.5D 固定机位基线

**全身门控**：要求左右肩、髋、膝、踝共 8 个关键点的可见性均 ≥0.45、人物框高度 ≥80 px、不贴边（边界余量 4 px）且 8 点均在画面内：

$$
\text{full\_body} \iff \min_{k\in\{\text{shoulders, hips, knees, ankles}\}} v_k \ge 0.45,\quad h_{box}\ge 80\ \text{px},\quad \text{box 不触边}.
$$

**一次性身体标定（`BodyCalibrator`）**：收集 $N=60$ 个通过全身门控的帧（代码默认 20，本实验使用 60），对每帧肩中点到髋中点的躯干像素长度 $s_i$ 取 90 分位，避免弯腰/手臂遮挡等前倾帧拉低尺度：

$$
s_{px}=\mathrm{P}_{90}(\{s_i\}),\qquad mpp=\frac{H_{torso}}{s_{px}},\qquad H_{torso}=H_{user}\times0.2857.
$$

默认 $H_{user}=1.75\ \mathrm{m}$，故 $H_{torso}\approx0.50\ \mathrm{m}$。地面线取校准窗口内踝部 $y$ 中位数加 5 cm 脚踝高度，水平原点固定在画面中心 $0.5W$（修复“每帧以髋为原点导致水平移动被抹掉”的问题）：

$$
y_{ground}=\mathrm{median}(y_{ankle})+\frac{0.05}{mpp},\qquad x_{origin}=0.5W.
$$

像素坐标 $(u,v)$ 映射到米制位置：$x=(u-x_{origin})\cdot mpp,\ y=(y_{ground}-v)\cdot mpp,\ z=0$。校准完成前只输出 head rotation，不输出身体 tracker。

### 2.5 3D 主干：InstantHMR + Pose3DSolver

**输入预处理（InstantHMR 默认权重，224×224）**：以 2D 检测框为中心取边长 $\max(w,h)\times1.2$ 的正方形裁剪，缩放到 224×224，RGB 按 ImageNet 均值/方差归一化；CLIFF 条件为

$$
c=\left[2\frac{c_x}{W}-1,\ 2\frac{c_y}{H}-1,\ \frac{\max(w,h)}{\max(W,H)}\right].
$$

**输出**：`mhr_params`（204）、`shape_params`（45）、`cam_trans`（3）、`joints_2d`（70×2，裁剪归一化 [-1,1]）、`joints_3d`（70×3，身体中心米制，Y 向下）。绝对相机坐标由 $J_{cam}=J_{3d}+t_{cam}$ 给出（+X 图像右、+Y 下、+Z 远离相机）。

**Pose3DSolver**（`src/xdna1_mocap/pose3d.py`）：

1. **坐标翻转**：相机帧 → Unity/VRChat 追踪帧 $p_T=-p_{cam}$（绕 Y 轴 180°，使面向相机的人物 yaw≈0）。
2. **根节点与局部骨架分离**：以双髋中点为根，骨架相对向量 $r=-(p_{cam}-p_{hip})$；仅对根平移做低通（$\alpha=0.4$），并限制单帧步长 ≤0.25 m、距上次 >1.0 m 时保持，连续 10 帧异常后重捕获。
3. **水平原点锚定**：最初 12 帧的根 $x/z$ 中位数作为 play-space 原点并冻结；垂直方向不使用相机平移，而由局部骨架最低踝关节每帧重建地面（$y=0$），使 $hip_y$ 不随俯仰漂移。
4. **朝向**：髋/胸由左右髋/肩向量与躯干向上向量构造正交基并转四元数；若水平投影宽度小于阈值则回退上一帧/髋朝向；head 由耳线（缺失时眼线）与 neck→耳中点向量构造；脚由 toe_mid−heel 在水平面构造。四元数用最短弧（点积符号对齐）+ 最大单帧转角 + slerp 平滑。
5. **foot lock**：当脚高度接近地面且水平步长小于阈值时锁定；抬脚超过释放阈值或水平距离超过断开阈值时解锁。
6. **VRChat tracker 映射**：1 hip、2 chest、3 left_foot、4 right_foot、5 left_knee、6 right_knee、7 left_elbow、8 right_elbow；head 单独发送 position/rotation。膝/肘当前仅位置来自 MHR70，旋转暂复用 hip/chest（占位）。

**主角筛选**（解决 Adowa 围观人群抢框）：综合中心先验（σ=0.22）、下三分之一前景先验（框底 y2≥0.50H）、框大小、顶边/左右贴边惩罚、与上一帧连续性（水平/垂直距离 ≤0.22 匹配）；丢失后保持 5 帧，重捕获仅接受“中心前景且高度 ≥15% 画面”的候选。

### 2.6 面部捕捉与表情映射

- 模型：`keijiro/FaceLandmarkBarracuda` 导出的 MediaPipe `face_landmark` ONNX（输入 1×3×192×192，输出 468×3 像素坐标，2,440,358 B，SHA-256 `ed487104...baa8fb335`）。
- 运行方式：CPU FP32（2.26 ms）或 CPU XINT8（4.69 ms）；NPU 版本因 PReLU/Expand 不支持被切碎，精度失效（见 4.2 节）。
- 表情映射（`expressions.py`）：对 468 点计算 10 个几何比值（眼开度、嘴开度、嘴角抬升、眉高、嘴宽等），经中性脸校准（20 帧）映射到 16 个 Unified Expressions 键：`EyeClosedLeft/Right`、`EyeWideLeft/Right`、`BrowInnerUpLeft/Right`、`BrowOuterUpLeft/Right`、`BrowLowererLeft/Right`、`JawOpen`、`MouthClosed`、`MouthCornerPullLeft/Right`、`MouthFrownLeft/Right`。该映射是几何启发式基线，不包含通视/吐舌/脸颊/吹嘴等键，也不是训练后的 blendshape 回归器；VRChat 的完整 52 ARKit 输入尚未覆盖。

### 2.7 VRChat OSC 输出

按照 VRChat OSC Trackers 文档发送：

- 身体 tracker：`/tracking/trackers/{1..8}/position`、`/tracking/trackers/{1..8}/rotation`；
- 头部：`/tracking/trackers/head/position`、`/tracking/trackers/head/rotation`；
- 表情：`/avatar/parameters/<Unified Expressions 键名>`（float，0–1）。

位置为米，旋转为 Unity 风格 Y-up 欧拉角（度）。`vrc-osc-bridge` 还提供追踪配置 JSON（`--tracking-config`）与 `--osc-addr/--osc-port`。

---

## 3. 实验设置与评价协议

### 3.1 公开测试视频

所有视频仅保存在本地测试目录，**不进入仓库**；如对外分发视频、抽帧或标注衍生图，必须保留作者、许可与来源并注明修改。

**表 3-1 测试视频与用途**

| 视频 | 来源/作者 | 许可 | 规格 | 用途 |
|---|---|---|---|---|
| Double Overhead Kettlebell Waiters Squat | Wikimedia Commons / Cavemantraining | CC BY-SA 4.0 | 1280×720，25 fps，OpenCV 实解 526 帧（完整容器约 22.08 s） | 2.5D 固定机位主验证；覆盖弯腰、过顶举、深蹲 |
| Adowa Dance 01 | Wikimedia Commons / Quami43 | CC BY-SA 4.0 | 1920×1080，25 fps，OpenCV 实解 929 帧 | 3D 主验证；含正面、侧面、背对、转身、手持机位与围观人群 |
| Karate, Hean Sandan | Wikimedia Commons | CC BY-SA 4.0 | 640×480，25 fps，733 帧 | 3D 远距离小目标负样本 |
| Burpee How To（排除） | Wikimedia Commons / Gyglim | CC BY-SA 3.0 | 1280×720，约 29.97 fps | 存在镜头剪辑与片尾卡，不满足固定机位/全程全身规格，未用于定量实验 |

### 3.2 模型清单与数据来源

**表 3-2 模型文件与校验值**

| 模型 | 文件大小 (B) | SHA-256（前/后） | 本工作用途 | 来源与许可 |
|---|---:|---|---|---|
| YOLOv8n-pose cut XINT8 | 3,662,512 | `b69b2d87…d18d4557b` | NPU 2D 姿态 | `jdominick05/ignite-xdna`（量化由上游提供） |
| Face Mesh ONNX | 2,440,358 | `ed487104…baa8fb335` | 面部 468 点 | `keijiro/FaceLandmarkBarracuda`（MediaPipe Face Mesh 导出） |
| InstantHMR 默认（原始 FP16） | 80,961,622 | — | 原始输入模型（FP16 直送 NPU 失败） | `momolesang/InstantHMR`；权重 CC BY-NC 4.0（仅非商用） |
| InstantHMR 默认静态 FP32 | 160,747,281 | `2aed6d6a…cea4ef60b` | 3D 主线 CPU 推理 | 由上述导出，1185 nodes；许可随权重 CC BY-NC 4.0 |
| InstantHMR 默认 Quark XINT8 | 42,180,020 | `68393b31…c49f89dd` | 量化精度/速度评估 | 本工作量化，仅评估 |
| InstantHMR medium-commercial ONNX | 129,345,069 | — | 可商用候选（原始网络） | `momolesang/InstantHMR`；代码 Apache-2.0，权重 SAM License |
| InstantHMR medium-commercial 静态 FP32 | 129,514,314 | `15b2b492…d703bd6` | 可商用候选 CPU FP32 | 由上述静态化，输入 288×288 |
| mhr-body ONNX | 12,676,712 | `eca2224d…04dac0fb` | mhr_params/shape_params → joints_3d/vertices | 同上（InstantHMR v1.1） |
| InstantHMR medium-commercial XINT8 | 33,398,890 | `6c15b5ab…5517add0` | 量化精度/速度评估 | 本工作量化，仅评估 |
| RTMW3D-X ONNX | 369,330,857 | `4a289c0e…f585ebcd` | 3D 备选（133 点 whole-body） | `Soykaf/RTMW3D-x`；上游 RTMW/MMPose（商用权重许可待专项审计） |
| RTMW3D-X 默认 Quark XINT8 | 93,378,186 | `430217dd…80dc6886` | 量化精度/速度/NPU 评估 | 本工作量化，仅评估 |
| RTMW3D-X 修复版 XINT8 | 93,378,283 | — | 补齐 Clip 后 NPU 编译评估 | 同上 |
| XDNA1 overlay xclbin | 4,149,726 | `d3b5e845…c469fe` | 全部 NPU 推理 | 官方 1.9.0 SDK / Phoenix 4×4 overlay |

### 3.3 计时与精度指标

- **延迟**：warm-up 后连续推理，报告单帧中位数（ms）；对 CPU 模型在空闲状态（无其他 Python 推理进程）下做 3 轮 × 20 次，给出中位数 ± 标准差（`docs/data/instanthmr_summary.json`、`rtmw3d_quant_summary.json`）；流水线吞吐为完整处理视频/摄像头采集的墙钟时间，包含解码/读取、推理、求解与写视频，**不包含** VRChat 客户端本身。
- **InstantHMR 量化误差**：以同帧 FP32 输出为参考，报告（a）去均值相对骨架 MAE：将 70 个 3D 关节各自减去均值后逐关节欧氏距离平均；（b）以双髋中点为根的相对骨架 MAE；（c）`joints_cam` 绝对坐标误差（包含 `cam_trans` 差异）；（d）`cam_trans` / `joints_2d` / `mhr_params` / `shape_params` 差异。**注意**：这是模型间一致性指标，不是对真实 3D 动捕的精度。
- **RTMW3D-X 量化误差**：以同帧 FP32 的 SimCC argmax 解码为参考，报告 body-17（COCO 17 个身体点）与全 133 点在 288×384 裁剪空间中的 2D MAE（crop px，1 bin=0.5 px）、z 轴 MAE（m，zRange=2.1744869）、均值分数、argmax 命中率与 logits 相关系数。
- **公开视频验证指标**：检出率、模式覆盖（`calibrating`/`full_body`/`full_body_3d`）、8 个身体 tracker 与 head 覆盖率、米制位置范围、yaw 范围、主角框位置、吞吐与逐阶段中位耗时。

---

## 4. 实验结果

### 4.1 NPU 微基准与 YOLOv8n-pose

**表 4-1 SESR-M7 超分模型（1×3×256×256，XINT8，30 次均值）**

| 指标 | NPU XINT8 | CPU XINT8 | CPU FP32 |
|---|---:|---:|---:|
| 输出范围 | −256…254 | −256…254 | −282.9…311.3 |
| 相对 CPU XINT8 相关系数 | **0.99969** | — | — |
| 相对 CPU XINT8 MAE（0–255 量纲） | **1.64** | — | — |
| 相对 FP32 相关系数 | **0.98723** | 0.98717 | — |
| 相对 FP32 MAE | **10.85** | 10.79 | — |
| 延迟 | **2.91 ms** | 14.97 ms | — |

关键工程发现：SESR 模型的输入 Q 节点为 scale=1.0、zp=128，正确输入是“像素−128（−128…127）”。早期喂 0…1 随机数导致全部量化成 0、输出退化为 bias，曾被误判为“数值错误”；修正输入后与 CPU XINT8 一致。这说明 **VitisAI EP 的数值错误首先应排查预处理是否匹配 Q 节点 scale/zero-point**。

**表 4-2 YOLOv8n-pose（640×640，XINT8）NPU 与 CPU 对比**

| 输入/场景 | NPU | CPU XINT8 | 备注 |
|---|---:|---:|---|
| 随机 [0,1] 输入，9 个 raw head（50 次均值） | **11.60 ms** | 42.51 ms（3.66×） | 9 输出与 CPU 相关 0.910–0.995；box 分支 0.991–0.995 |
| 真实图片 `assets/bus.jpg`（810×1080，letterbox 640） | 检测 4/4 | 检测 4/4 | 解码后特征相关 **0.99974** |

**表 4-3 `bus.jpg` 逐人 NPU vs CPU 解码对比**

| 检测目标 | CPU 分数 | NPU 分数 | 框 IoU | 关键点 XY MAE（最大） |
|---|---:|---:|---:|---:|
| 人 #1（中间） | 0.940 | 0.905 | 0.953 | 4.17 px（13.5 px） |
| 人 #2（左侧） | 0.924 | 0.924 | 0.985 | 2.18 px（13.5 px） |
| 人 #3（右侧） | 0.852 | 0.818 | 0.984 | 8.93 px（47.3 px） |
| 人 #4（边缘弱目标） | 0.321 | 0.223 | 0.968 | 3.28 px（10.1 px） |

解读：INT8 量化使置信度下降 0.02–0.10，关键点坐标基本落在同一个 stride-8 网格（6.75 px）内。对 VRChat 骨骼姿态可忽略，但背景弱目标可能被压低，**建议实际阈值取 0.35–0.45 或加入跨帧确认**（测试中阈值 0.25 曾在背景墙面装饰上出现 0.56 分误检）。

### 4.2 实机摄像头测试（1280×720@30fps）

**表 4-4 摄像头姿态追踪 100 帧连续测试**

| 指标 | 实测值 |
|---|---|
| 采集/处理帧数 | 100 帧（约 3.35 s） |
| 端到端帧率（含摄像头读取） | **29.8 fps**（摄像头 30 fps 上限） |
| 各阶段中位耗时 | 摄像头读取 9.04 ms｜预处理 4.51 ms｜**NPU 推理 11.25 ms**｜解码+NMS 7.12 ms |
| 纯流水线耗时（预处理+NPU+解码+NMS） | **NPU 22.20 ms** vs CPU XINT8 59.20 ms（2.67×） |
| 主目标检出率 | **100/100 帧** |
| 主目标置信度 | 均值 0.934（最小 0.881，最大 0.963） |
| 末帧 CPU vs NPU | CPU 1 人 0.963；NPU 1 人 0.953；9 个 raw head 相关 0.88–0.985 |

重要限制：本机摄像头取景为**头肩特写**，YOLOv8n-pose 仅鼻/眼/耳与底边肩部可见（肩可见性 <0.5，肘/腕/髋/膝/踝全部不可见），因此这次测试验证了 NPU 实时性和检测链路，但**不是全身动捕质量验证**。全身验证由第 4.3/4.4 节公开视频完成。

**表 4-5 MediaPipe Face Mesh 468 点三种运行方式对比（460 px 裁切）**

| 运行方式 | 延迟（均值） | 相对 FP32 关键点误差 | 结论 |
|---|---:|---|---|
| CPU FP32 | **2.26 ms** | 基准 | 可用 |
| CPU XINT8 | **4.69 ms** | 均值 **3.63 px**，中位 3.21，p95 7.30，最大 13.97 | 可用 |
| NPU（XINT8 + 真 xclbin） | 6.27 ms | 均值 **30.77 px**，p95 57.39，最大 75.90；presence 34.0 vs 28.5 | **不可用** |

原因：XDNA1 的 `AMD_AIE2_4x4_Overlay` 不支持 `prelu` 与 `expand`，23 个 PReLU 及前后 `fix2float/float2fix` 节点被切到 CPU，图被切碎，量化误差在反复跨 EP 传递中累积，导致 468 点整体发散且速度比 CPU XINT8 更慢。面部当前采用 **CPU FP32 或 CPU XINT8**，其中 CPU FP32 延迟最低，XINT8 虽慢但精度仍可用。

### 4.3 2.5D 公开视频验证（Kettlebell，526 帧）

**表 4-6 Kettlebell 主结果（2D NPU + 2.5D 求解，`--smooth 1 --body-calib 60`）**

| 指标 | 数值 |
|---|---|
| 解码/处理帧数 | 526 帧（1280×720，25 fps 源） |
| 总耗时 / 吞吐 | **15.412 s / 34.13 fps**（含解码、NPU 推理、求解、写标注 mp4） |
| pose 检出率 / 分数均值 | **100%**（526/526） / **0.9316** |
| 单帧中位耗时 | pose 19.68 ms，solve 0.09 ms，total 19.79 ms |
| tracker 模式 | `calibrating` 60 帧 + `full_body` **466 帧** |
| 8 个身体 tracker 覆盖率 | 各 466/526（校准后 100%） |
| head rotation / head position | 468 / 408 帧（部分帧鼻/眼可见度不足时省略 head） |
| 标定结果 | `meters_per_pixel=0.003889`，`ground_y_px=644.86`，`origin_x_px=640.0`，`torso_px=128.56`（p90），`samples=60` |

**表 4-7 Kettlebell 位置范围（米，Z=0）**

| Tracker | X 范围 | Y 范围 |
|---|---|---|
| 1 hip | −0.2178 … 0.0778 | 0.4389 … 1.0923 |
| 2 chest | −0.2489 … 0.0156 | 0.8745 … 1.7145 |
| 3 left foot | −0.5600 … 0.2489 | 0.0000 … 0.1744 |
| 4 right foot | −0.7778 … 0.2489 | 0.0000 … 0.1744 |
| 5 left knee | −0.4356 … 0.2489 | 0.3611 … 0.5789 |
| 6 right knee | −0.5600 … 0.1556 | 0.3611 … 0.5789 |
| 7 left elbow | −0.4667 … 0.2489 | 0.5167 … 1.9478 |
| 8 right elbow | −0.4978 … 0.3111 | 0.5789 … 2.0101 |

**表 4-8 典型帧髋高（按 1.75 m 身高 / 0.50 m 躯干假设）**

| 帧 | 画面动作 | 模式 | hip Y (m) |
|---:|---|---|---:|
| 0 | 弯腰提壶铃 | calibrating | 0.66 |
| 30 | 起身中 | calibrating | 0.89 |
| 60 | 站姿持壶铃 | full_body | 1.03 |
| 78 | 自然站立 | full_body | 1.00 |
| 131 | 过顶举 | full_body | 1.05 |
| 210 | 过顶举+分腿 | full_body | 0.91 |
| 288 | 深蹲 | full_body | 0.53 |
| 367 | 站立举铃 | full_body | 1.03 |
| 498 | 弯腰放铃 | full_body | 0.75 |

**标定消融（核心实证）**：

- 逐帧按检测框高度缩放（$mpp=1.75/h_{box}$、地面 $=y_2$）时，人物框高度在 285.5–644.5 px 间变化（均值 531.2 px，标准差 81.8 px，**CV=0.154**），深蹲/举手/阴影导致 hip Y 在 0.4646–1.1449 m 间剧烈跳变，脚 Y 最高 0.4179 m，第 0 帧弯腰时髋高反而 1.139 m。
- 改用 20 帧中位数标定会过早采到弯腰帧（torso 仅 88.4 px → mpp=0.005654），hip Y 0.62–1.57 m、chest 达 2.47 m；最终改为 **60 帧 + p90** 后恢复正常（表 4-6/4-7）。
- 图 5 展示 526 帧检测框高度变化及框底与踝部像素偏差（偏差范围约 −10…+67 px，说明框底并不等于脚底，阴影与姿态会污染地面线）。

![图 5 Kettlebell 检测框尺度变化与框底-脚踝偏差](figures/fig5_kettlebell_scale.png)

### 4.4 3D 公开视频验证（Adowa，929 帧）

运行配置：YOLOv8n-pose NPU + InstantHMR 默认静态 FP32 CPU；`--smooth 0.6 --frames 0`，`--no-face --dry-run`。

**表 4-9 Adowa 929 帧 3D 主结果**

| 指标 | 数值 |
|---|---|
| 总耗时 / 吞吐 | **67.07 s / 13.85 fps**（1080p 解码 + NPU 2D + CPU InstantHMR） |
| 单帧中位耗时 | pose 18.34 ms；solve 50.23 ms（其中 pose3d 48.26 ms）；total 68.51 ms |
| pose 检出率 / 分数均值 | 100% / 0.8784 |
| tracker 模式 | **929/929 帧 `full_body_3d`** |
| 覆盖 | 8 个身体 tracker 位置+旋转、head position+rotation 均 **929/929** |
| hip 位置范围 (m) | x −0.42…1.22；y 0.25…0.74；z −0.63…3.27（均值 x 0.39, y 0.57, z 1.38） |
| chest 位置范围 (m) | x −0.35…1.18；y 0.74…1.23；z −0.53…3.31 |
| 脚部 y 范围 (m) | 0.00…0.33（最低点被地面锚定为 0） |
| hip / chest yaw | −180.0°…+179.9° / −179.9°…+179.2°；hip pitch −24.4°…43.3°，roll −19.9°…26.5° |
| 主角框 | 全片 y2 ≥ **0.666×H**（均值 0.876H），cx 0.242–0.704W；框高 443–1002 px（均值 684 px）；16 帧抽检 16/16 锁定舞者 |

![图 4 Adowa 929 帧 3D 流水线逐帧输出](figures/fig4_adowa_trace.png)

**3D 验证发现并修复的问题**（均已在代码中实现）：

1. **HMR 相机平移噪声导致骨架拉伸/压缩**：初版直接以 hip 绝对坐标作根，肢体随根缩放；改为 hip-relative 骨架 + 根节点低通/跳变门控。
2. **俯仰/手持导致垂直漂移**：旧结果 hip y 最高到 2.32 m；改为每帧用局部骨架最低踝关节重建地面，初始 12 帧水平中位锚定原点；修正后 hip y 0.25–0.74 m。
3. **多人场景选到围观者**：旧 max-score 大量跳到背景人群；加入前景/中心/面积/贴边/连续性/丢失保持/重捕获规则后，全片框底 ≥0.666H，16/16 抽帧正确。
4. **远距离小目标失效（Karate Hean Sandan 负样本）**：640×480 下人物框仅 43×108–70×169 px，InstantHMR `cam_trans` 发散到 z 7.7–12.5 m、x ±3.5 m，hip y 异常，输出不可用。结论：当前 3D 模式要求人物像素高度充足（Adowa 有效样本约 443–1002 px）。

**3D 已知限制**：Adowa 机位手持移动 + 舞者前移导致根节点 z 漂到 3.27 m（舞者实际前移约 1 m），说明深度是单目相对估计、不能当卷尺；跳跃/腾空会被“最低脚踝锚定”强行压回地面；膝/肘旋转为占位；脚部旋转范围较小；尚无真实全身摄像头 + VRChat 客户端实机验证。

### 4.5 3D 模型与 XDNA1 NPU 评估

![图 2 主要模型单帧推理延迟对比](figures/fig2_latency.png)

![图 3 3D 模型量化精度对比](figures/fig3_quant_accuracy.png)

#### 4.5.1 InstantHMR 默认权重（CC BY-NC 4.0，224×224）

**工具链尝试**：

| 尝试 | 结果 |
|---|---|
| 原始 FP16 `instanthmr.onnx` 直送 VitisAI | 纯 CPU fallback，无 NPU 子图 |
| 静态 FP32（1185 nodes）直送 VitisAI | 编译约 352 s，生成 161 MB xmodel，但日志大量 `NO DPU Subgraph Create!`；输出与 CPU maxdiff=0、单次约 260.9 ms → 实际仍是 CPU fallback |
| Quark 默认 XINT8（42.18 MB；1794 Dequantize / 1058 Quantize / 317 Conv） | 精度不可用（下表）；CPU 比 FP32 慢约 2× |
| XINT8 → VitisAI NPU 编译 | 运行 18+ 分钟未产出有效结果，缓存只有 xclbin 与 0 字节 `compiled.*.xmodel`，随后进程消失；**不能宣称跑通** |

**表 4-10 InstantHMR 默认权重 XINT8 vs FP32（16 帧 Adowa，统一 repo 224 预处理，`docs/data/instanthmr_summary.json`）**

| 指标 | 数值 |
|---|---:|
| 去均值相对骨架 MAE | **0.1289 m**（逐帧 0.0603–0.1847 m） |
| 双髋为根相对骨架 MAE | 0.1608 m |
| 单关节最大误差 | 0.5619 m |
| `joints_cam` 绝对 MAE / p95 / max | **0.9311 / 1.6141 / 1.9339 m** |
| `cam_trans` 平移差 | 0.9031 m |
| `joints_2d` 归一化坐标绝对差均值 | 0.0838（约 9.4 px @224 裁剪） |
| `mhr_params` 最大绝对差 | 1.895 |
| `shape_params` 最大绝对差 | 0.684 |
| CPU 延迟（20×3 次，纯模型） | FP32 **56.5 ± 1.0 ms** → XINT8 **111.8 ± 2.0 ms** |

注：早期 8 帧台架曾记录 `joints_cam` 平均误差 0.707 m（p95 1.09，max 1.18）、`joints_2d` 约 12.6 px、shape 最大差 0.60；本报告统一采用 16 帧协议重测上表，两者均说明 XINT8 不可用于 3D 输出。XINT8 相对骨架误差看似只有 0.129 m，但根平移差 0.90 m 与关节最大 0.56 m，对 VRChat tracker 位置不可接受；结合旧版 NPU 编译失败，该路线关闭。

#### 4.5.2 InstantHMR medium-commercial（v1.1，可商用权重）

- **模型结构**：`instanthmr-medium-commercial.onnx`（129,345,069 B）输入 `image [1,3,288,288]` + `cliff_cond [1,3]`，输出 `mhr_params [1,204]`、`shape_params [1,45]`、`cam_trans [1,3]`、`joints_2d [1,70,2]`（像素坐标）；3D 关节需第二步 `mhr-body.onnx`（12,676,712 B）输入 mhr/shape，输出 `joints_3d [1,70,3]` 与 `vertices [1,18439,3]`。
- **许可**：官方代码 Apache-2.0；权重 SAM License（非 CC BY-NC，可商用）。项目 README 标称 PA-MPJPE 72.2 mm（低于默认权重 48.8 mm；InstantHMR 原论文报告默认模型在 EMDB 48.8 mm、3DPW 40.0 mm、RICH 41.7 mm）。
- **预处理**：官方 v1.1 语义为 bbox 1.2× 扩展后再 1.2× 正方形裁剪（总边长 1.44×max(w,h)）缩放到 288×288；CLIFF 条件使用焦距 fallback $f=1.05\sqrt{H^2+W^2}$：$[\arctan((c_x-W/2)/f),\ \arctan((c_y-H/2)/f),\ s/f]$；RGB ImageNet 归一化。

**表 4-11 medium-commercial 与默认 InstantHMR 的 CPU FP32 对比（16 帧 Adowa，两模型均按 v1.1 预处理协议）**

| 指标 | 数值 |
|---|---:|
| 相对骨架 MAE（去均值，以默认 InstantHMR 为参考） | **0.1274 m**（逐帧 0.0425–0.1984 m） |
| 单关节最大误差 | 0.4670 m |
| `cam_trans` 平均差 | 1.044 m（两模型绝对尺度/约定不同） |
| 旧默认 FP32 延迟（224 纯模型） | 57.4 ± 1.2 ms |
| 新网络 FP32 延迟（288 纯网络） | **34.3 ± 0.7 ms** |
| mhr-body 延迟 | **9.2 ± 0.7 ms** |
| 网络+mhr-body 顺序执行纯推理（不含预处理） | 50.2 ± 5.6 ms（分项和为 43.5 ms） |
| 端到端含预处理 | 52.4 ± 2.6 ms |

**表 4-12 medium-commercial Quark 默认 XINT8（48 帧标定，210.3 s，33,398,890 B）**

| 指标 | 数值 |
|---|---:|
| 相对骨架 MAE（vs 本模型 FP32） | **0.5746 m**（逐帧 0.4882–0.6908 m） |
| `cam_trans` 差 | 2.809 m |
| `joints_2d` 像素差均值 | 0.276 px（2D 头保持好） |
| `mhr_params` 最大绝对差 | 4.606 |
| `shape_params` 最大绝对差 | 3.585 |
| CPU 延迟（纯网络） | FP32 34.6 ± 1.1 ms → XINT8 **63.1 ± 1.3 ms** |

结论：medium-commercial **可作为商用场景的 CPU FP32 备选**，但 XINT8 精度远低于可用线，未继续做 NPU 编译；也尚未接入 `xdna1_mocap`（需要 288 输入、两步推理及尺度约定适配）。

#### 4.5.3 RTMW3D-X（133 点 whole-body 3D）

- **模型**：`rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx`（369,330,857 B；550 nodes；140 Conv、9 MatMul）。输入 `input [1,3,384,288]`；输出 SimCC logits：`output [1,133,576]`（x）、`1554 [1,133,768]`（y）、`1556 [1,133,576]`（z）。
- **上游结果**：RTMW 论文（arXiv:2407.08634）报告 RTMW3D-x 在 H3WB 测试集 MPJPE **0.057 m**（即 57 mm），COCO-WholeBody AP **68.0**（384×288）；133 点按 COCO-WholeBody 布局（0–16 为 COCO-17 身体点，17–22 为脚部 6 点，23–132 为面部/手部）。
- **预处理与解码**（按 rtmlib-ts 语义）：bbox padding 1.25、保持宽高比 letterbox 到 288×384、ImageNet RGB 归一化；对 133 个关键点逐轴 argmax：

$$
\hat x=\frac{a_x}{576}s_w-\frac{s_w}{2}+c_x,\qquad
\hat y=\frac{a_y}{768}s_h-\frac{s_h}{2}+c_y,\qquad
\hat z=\frac{a_z}{576}z_{range}-\frac{z_{range}}{2},\quad z_{range}=2.1744869\ \mathrm{m}.
$$

其中 x/y 为源图像像素坐标，z 为 root-relative 深度（米），**模型不输出相机平移/绝对尺度**；要落到米制 play-space 需另用框高/身高估 mpp 与相机深度。

**CPU FP32 实测**：16 帧 Adowa 采样中位 **128.1 ± 10.0 ms/帧**（空闲状态 3×20 次；早先单跑 121–138 ms）；z 范围约 ±0.2 m；按儿童身高 1.15 m 假设，脊柱中位长 0.43 m，肩/髋 3D 方向在正面/背面帧翻转合理。速度明显慢于 InstantHMR（网络+mhr-body 约 43.5–52 ms），且无 camera translation，因此即使不谈 NPU，CPU 上也未体现替代价值。

**FP32 直送 VitisAI EP**：加载 28.7 s，缓存仅 `4x4_genuine.xclbin` + `context.json`（无 xmodel）；首跑 129.2 ms、warm 121.6 ms、CPU 122.4 ms，三输出 maxdiff=0 → **CPU fallback**。

**表 4-13 RTMW3D-X Quark XINT8 各变体 vs FP32（16 帧 Adowa，`docs/data/rtmw3d_quant_summary.json`）**

| 变体 | CPU 中位延迟 (ms) | Body-17 2D MAE x/y（crop px） | Body-17 z MAE (m) | 全 133 点 x/y（crop px） | 全 133 z MAE / p95 (m) | 分数均值 | Logits 相关 x/y/z | Body-17 argmax 命中 x/y/z |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32（基准） | 128.1 ± 10.0 | 0 / 0 | 0 | 0 / 0 | 0 / 0 | 0.683 | 1 / 1 / 1 | 1 / 1 / 1 |
| 默认 XINT8（Pow2 MinMSE） | 213.0 ± 9.3 | **81.66 / 116.61** | 0.1026 | 94.43 / 167.51 | 0.1013 / 0.3247 | 0.115 | 0.222 / 0.191 / 0.764 | 0.00 / 0.00 / 0.02 |
| MinMax XINT8 | 82.9 ± 14.8 | 94.58 / 76.72 | 0.1067 | 138.64 / 153.43 | 0.0949 / 0.2341 | 0.160 | −0.106 / 0.238 / 0.633 | 0.00 / 0.00 / 0.01 |
| per-channel XINT8 | 134.3 ± 19.5 | 98.45 / 105.22 | 0.0789 | 132.25 / 188.97 | 0.1058 / 0.3133 | 0.135 | 0.052 / 0.245 / 0.800 | 0.00 / 0.00 / 0.02 |
| 仅量化 Conv + per-channel | 108.6 ± 25.9 | 77.75 / 91.11 | 0.0851 | 118.68 / 125.15 | 0.1063 / 0.3020 | 0.135 | 0.349 / 0.193 / 0.782 | 0.01 / 0.00 / 0.01 |
| 排除全部 MatMul | 93.2 ± 64.2 | 96.22 / 103.32 | 0.0783 | 132.67 / 189.54 | 0.1051 / 0.3058 | 0.135 | 0.050 / 0.248 / 0.800 | 0.00 / 0.00 / 0.04 |

默认 XINT8 标定 48 帧、量化耗时 481.7 s、产物 93,378,186 B。所有 5 个 XINT8 变体 body-17 2D 误差均高达 **76–117 crop px**（288×384 裁剪的约 26%–41% 宽度/高度），x/y 方向 logits 相关仅约 −0.11…0.35，SimCC argmax 几乎完全跳变；z 方向因分布更平滑相关性较高（0.63–0.80），但 z MAE 仍约 0.078–0.107 m。结论：**Quark 默认与这些手工变体均无法保留 SimCC 的坐标分类精度**。

**XINT8 → VitisAI NPU**：

1. Quark 生成的 XINT8 图中 3 个 `Clip` 节点缺省 max 输入（位于 `/mlp/...`、`/mlp2/...`、`/gau/ln/...`），XIR 报 `cancel xir conversion, not support clip min&max default value`，导致首个 DPU 子图构建失败并崩溃/回退。
2. 手写补丁给 3 个 `Clip` 增加显式 `max=1e30` 常量后，VitisAI 编译成功（加载 164.8 s），生成 **152,649,513 B xmodel**、**9 个 IPU 子图**（`deviceSubgraphCount.IPU=9`）；日志同时显示 `/gau/MatMul_output_0` 的 `matmul-fix` 因 `AMD_AIE2_4x4_Overlay` 不支持 SIGN 输入类型（8088）被划到 CPU。
3. 运行阶段在第一个 DPU 子图 `subgraph_(/Concat_1_output_0_vaip_1659)` 报 **`DPU timeout (30.0 s) ... ERT_CMD_STATE_ERR`**；重新以随机输入加载缓存复现相同超时，未得到可用 NPU 输出。

结论：**RTMW3D-X 在本机 XDNA1（4×4）上量化精度与 DPU 运行均未通过**，暂不接入 `xdna1_mocap`。

#### 4.5.4 FaceMesh PReLU 重写、MiDaS 深度与 BlazePose GHUM 的 NPU 量化补充（2026-12-18）

本节记录围绕“把尽可能多负载放在 NPU 上，仅当 NPU 完全不可用时才退 CPU/GPU”完成的三组补充实验；机器可读汇总见 `docs/data/blazepose_npu_summary.json` 与 `docs/NPU_FIRST_POLICY.md`。

**(a) FaceMesh NPU 复活尝试（精确代数重写 PReLU）**

原 `face_landmark_barracuda.onnx` 的 23 个 per-channel PReLU 无法在 NPU 上正确执行（原 NPU 误差 30.77 px）。利用恒等式

$$
\mathrm{PReLU}(x,\alpha)=\mathrm{ReLU}(x)-\mathrm{Conv}_{1\times1,\ depthwise}\big(\mathrm{ReLU}(x)-x,\ \alpha\big)
$$

将全部 PReLU 改写为 `Relu → Sub → Conv(group=C) → Sub`（FP32 与原子图逐值完全相等），再 Quark 量化得到 829,187 B 的 XINT8 子图。NPU 可编译运行，但：

- 460×460 crop 相对 FP32 误差均值 **6.51 px / p95 12.16 / max 20.11**（原模型 NPU 为 30.77 px），presence 36.5，精度可用；
- 延迟 **13.81 ms（中位 13.7 ms）**，而 CPU FP32 仅 **2.26 ms**、CPU XINT8 4.69 ms；
- 另一 per-channel `Mul` 等价变体精度相近但 NPU 14.6 ms；固定 scalar LeakyReLU 替换全部 PReLU（25–280 px）和逐层 tuned scalar（25.89 px）均不可用。

结论：FaceMesh NPU 路径“能跑但慢约 6×”，仅在显式要求 NPU 面捕时通过 `*preluconv*.onnx` 模型启用，默认面捕仍用 CPU FP32。

**(b) MiDaS-Small 单目深度 NPU（储备，不接主线）**

从 `Heliosoph/midas-small-onnx` 下载并静态化为 195 nodes 子图（输入 `image [1,3,256,256]`，输出 `[1,1,256,256]`，MIT 许可）。Quark XINT8 产物 16,860,113 B，NPU 中位 18.21 ms / 均值 18.36 ms，CPU FP32 20.96 ms。与 FP32 参考的相关系数：raw_check **0.96785**（线性拟合 MAE 43.22）、Adowa frame300 **0.84356**（MAE 110.59）；CPU XINT8 对应 0.96602 / 0.85950，说明 NPU 数值基本对齐 CPU XINT8。但输出为相对逆深度，缺乏 2D→3D lifting、绝对尺度与脚部深度可信度验证，暂不接入主链。

**(c) BlazePose GHUM full（33 点 3D）NPU 路线闭环**

模型来自 Hugging Face `unity/inference-engine-blaze-pose`（Apache-2.0；论文 arXiv:2206.11678），输入 `[1,256,256,3]` NHWC RGB `[0,1]`，输出 33 点 2D + 33 点 hip-centred 米制 world landmarks（+X 图像右、+Y 下、+Z 远离相机，与现有 `Pose3DSolver` 约定一致）。提取纯 CNN 子图（155 nodes，去掉 detection/aux 输出，FP32 12,505,800 B）后，CPU FP32 纯推理中位 **2.53 ms**（均值 2.87 ms）；相对 InstantHMR FP32 的 16 帧 Adowa 关节位置 MAE 均值 0.138 m（髋中心，髋 0.032 / 肩 0.082–0.090 / 膝 0.135–0.142 / 踝 0.173–0.225 m），hip/chest/head/foot 原始旋转角差分别 17.8°/15.6°/34.0°/40.1–53.9°（仅作为模型间一致性参考，不是 3D 真值）。重量化瓶颈如下（16 帧 Adowa，统一以同一模型 FP32 CPU 输出为参考）：

**表 4-13a BlazePose GHUM full 量化方案对比（`docs/data/blazepose_npu_summary.json`）**

| 方案 | lm xy MAE / p95 / max（256 crop px） | world MAE / p95 / max（m） | 延迟与成本 | 结论 |
|---|---:|---:|---|---|
| FP32 CPU（参考） | 0 | 0 | 2.53 ms 中位；12.5 MB | 基准 |
| **per-tensor XINT8（NPU 兼容）** | **50.70 / 98.0 / 126** | **0.783 / 1.41 / 1.71** | NPU **4.63 ms**；编译 12 s；xmodel 10.2 MB | 精度报废 |
| 仅 per-tensor 权重 + FP32 激活 | 119.01 / 200.2 / 256 | 1.212 / 2.23 / 2.63 | 仿真 | 权重动态范围是首要误差源 |
| 仅 per-channel 权重 + FP32 激活 | 3.78 / 9.9 / 22 | 0.054 / 0.13 / 0.27 | 仿真 | 权重必须 per-channel |
| 仅 int8 激活（权重全 FP32，默认标定） | 7.81 / 17.8 / 26 | 0.160 / 0.31 / 0.46 | Quark `nodes_to_exclude` | 即使权重完美仍有 ~8 px / 0.16 m |
| 仅 int8 激活（权重全 FP32，MinMax） | 8.06 / 17.8 / 31 | 0.215 / 0.43 / 0.70 | 同上 | 同上 |
| CPU per-channel XINT8（MinMax / 默认） | 9.97 / 23.5 / 47；8.15 / 19.8 / 37 | 0.221 / 0.492 / 0.607；0.182 / 0.354 / 0.486 | CPU-only | NPU 不支持 per-channel |
| **per-channel XINT8 → NPU** | 31.69 | 0.591 / — / 1.726 | 编译 **589 s**；xmodel **379 MB**；NPU 17.50 ms | 输出与 CPU 量化不一致，不可用 |
| 权重裁剪 `k×rms`（k=2/5/20）+ per-tensor | 6.30 / 30.75 / 76.01 | 0.148 / 0.407 / 1.140 | — | 裁剪前 FP32 误差已达 0.6–6 m，离群权重不可剪 |
| 多级残差权重拆分（2/3/4 层，每层 per-tensor） | 14.59 / 12.97 / 15.54 | 0.220 / 0.247 / 0.272 | 2–4× Conv 数 + 额外 Add 量化 | 权重误差→0，但新增 Add 量化把误差顶在激活量化地板 |
| 输出通道分组拆分（2/4/8 组 + Concat/Gather） | 55.2 / 51.4 / 66.5 | 0.716 / 0.610 / 0.686 | 同量级 + Gather/Concat | 不优于残差拆分 |

根因与结论：

1. 模型由 TensorFlow BatchNorm 折叠而来，73 个 Conv 中 20 个 `maxabs/rms > 20`、最高 **73.6**；per-tensor int8 步长过大，小权重被大量舍入为 0。Quark `enable_npu_cnn=True` 明确只支持 per-tensor 权重（`per_channel=True` 被拒绝）；强行把 per-channel 的 bias `DequantizeLinear` 折回 FP32 后虽然编译通过，但 VitisAI 生成的 379 MB xmodel 输出错误且耗时 17.5 ms。
2. 即使权重完全 FP32，73 层 per-tensor uint8 激活量化本身也造成 **7.8–8.1 px / 0.16–0.22 m** 误差，已接近 per-channel CPU XINT8 的总误差（8.15 px / 0.182 m）；要再降只能做 QAT 或每通道激活量化，均超出当前 XDNA1 PTQ 工具链。
3. 速度上没有收益：BlazePose full FP32 CPU（2.53 ms）比 NPU per-tensor XINT8（4.63 ms）更快。
4. 因此 BlazePose 路线关闭；`--pose3d-provider auto/npu` 对 InstantHMR 直接回退 CPU FP32 并在结果 JSON 写入 `fallback_reason`，`--pose-provider auto` 与 `--face-provider auto` 提供 NPU 优先、异常自动回退 CPU 的统一封装（新增 `tests/test_cli_fallback.py`）。

#### 4.5.5 NPU/CPU 两阶段重叠调度（2026-12-18）

针对“VRChat 占 GPU、CPU 3D 是吞吐瓶颈（InstantHMR ≈48 ms）、而 NPU 前端（pose ≈12–22 ms、face ≈14 ms）在每帧内与 3D 串行等待”的问题，`MocapPipeline` 拆出 `observe_frame(frame)`（只含无状态依赖的 NPU pose + face detect）与 `process_frame(frame, observation=...)`（主线程做表情/校准 + CPU 3D + solver + OSC）。CLI 增加 `--overlap-npu`：单 worker 线程预取下一帧的 `observe_frame()`，主线程并行执行当前帧 CPU 部分，帧序严格一一对应；OpenCV 读帧仍在主线程，写入/标注发生在处理后。

**表 4-13b 重叠调度受控 A/B（Adowa 前 120 帧；NPU pose + NPU FaceMesh preluconv + CPU InstantHMR；`--dry-run`）**

| 配置 | 帧数 | 墙钟耗时 | 吞吐 | pose 中位 | face 中位 | pose3d 中位 | 主线程 total 中位 | tracker 模式 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 串行（默认） | 120 | 10.228 s | **11.73 fps** | 19.45 ms | 14.59 ms | 45.88 ms | 81.59 ms | `full_body_3d` 120/120 |
| `--overlap-npu` | 120 | 6.596 s | **18.19 fps（1.55×）** | 21.76 ms | 15.32 ms | 49.12 ms | 51.15 ms | `full_body_3d` 120/120 |

- 等价性校验：两次运行 `pose_score_mean` 均为 0.875，`tracker_position_ranges` / `tracker_rotation_ranges` 逐项相等，末帧表情键值差 >0.05 的项数为 0；证明重叠只改调度、不改模型输出（`tests/test_overlap.py` 另加单测固定该行为）。
- 全片 929 帧 `--overlap-npu`：**50.734 s / 18.31 fps**，929/929 `full_body_3d`；主线程 total 中位 51.06 ms（pose3d 48.95 ms），pose 中位 21.97 ms、face 中位 15.30 ms 被并行隐藏。串行 929 帧基线为 13.85 fps / 68.51 ms。
- 说明：`--overlap-npu` 模式下 `pose`/`face` 计时来自 worker 线程，`total` 为主线程阶段耗时，吞吐以墙钟 `fps` 为准；Adowa 为远景舞蹈，人脸检出率仅约 1%，但重叠机制与是否检出人脸无关。数据见 `docs/data/npu_overlap_summary.json`。

**摄像头实时补充（2026-12-18，1280×720@30fps，100 帧，用户坐姿头肩构图，NPU pose + NPU preluconv FaceMesh + CPU InstantHMR，`--dry-run`）**

- 为测量 3D 重叠调度而强制加载 InstantHMR（`--pose3d-model ...`）：串行 **10.91 fps**（9.162 s，total 中位 89.92 ms）→ `--overlap-npu` **17.33 fps**（5.769 s，total 中位 55.57 ms，**1.59×**）；三段 provider 均符合策略（pose=npu、face=npu、pose3d=cpu 带 `fallback_reason`），无 NPU 回退。
- 注意：当前是头肩构图，强制 3D 时 `full_body_3d` 的 tracker 几何不具备解剖意义，仅用于调度延迟基准且未发送 OSC；实际当前场景应不加载 `--pose3d-model`。去掉 `--pose3d-model` 的真实运行（`--overlap-npu`，auto provider）为 **28.96 fps**（100 帧 3.453 s，受 30 fps 摄像头上限约束），**100/100 `head_only`**，face 校准 20/20、检出率 71%，pose/face 均为 NPU 且无回退；主线程 total 中位 0.49 ms。抽帧预览显示 468 点面网与骨架标注贴合正常（预览图 `D:\RyzenAI-Test\live\camera_overlap_headonly.jpg`，不入库）。

### 4.6 横向对比总表

**表 4-14 已实测配置对比**

| 配置 | 推理后端 | 吞吐 / 单帧延迟 | 身体 3D/旋转 | 关键精度/限制 | 状态 |
|---|---|---|---|---|---|
| YOLOv8n-pose 2D | NPU | 11.60 ms（随机 50 次均值）；摄像头端到端 29.8 fps | — | 4/4 人 IoU 0.953–0.985；弱目标分数下降 | **可用** |
| FaceMesh 468（原版） | CPU FP32 / XINT8 / 原版 NPU | 2.26 / 4.69 / 6.27 ms | — | CPU XINT8 均值 3.63 px；原版 NPU 30.77 px | **CPU 可用，原版 NPU 不可用** |
| FaceMesh 468（`preluconv` 重写） | CPU XINT8 / NPU | 4.4 / 13.81 ms（NPU 中位 13.7） | — | NPU 6.51 px/p95 12.16/max 20.11；CPU 更快更准 | **NPU 可跑但慢约 6×，显式启用** |
| BlazePose GHUM full 3D | CPU FP32 / CPU per-channel XINT8 / NPU per-tensor XINT8 | 2.53 / — / 4.63 ms（NPU） | 33 点 3D world landmarks，无根平移 | per-tensor NPU 50.70 px / 0.78 m；per-channel CPU 8.15 px / 0.18 m；per-channel NPU 379 MB、输出错误 | **不可用，路线关闭** |
| MiDaS-Small 深度 | CPU FP32 / NPU XINT8 | 20.96 / 18.36 ms（中位 18.21） | 相对逆深度 256×256 | 相关 0.968（raw_check）/0.844（Adowa frame300）；未做 3D lifting | **NPU 可跑，研究储备未接入** |
| NPU-first 自动回退封装 | NPU pose/face + CPU InstantHMR | 20 帧 Adowa `full_body_3d` 全通过；各 provider 摘要含 `fallback_reason` | 同现有 3D 求解器 | `--pose/face/pose3d-provider auto`；异常自动 CPU | **已接入 + 单测** |
| 2.5D 基线（Kettlebell） | NPU 2D + CPU 2.5D | 34.13 fps（720p 含写视频）；pose 19.68 ms | Z=0，无旋转 | 466/526 full_body；标定后髋高 0.44–1.09 m | **固定机位基线** |
| 3D 主线（Adowa，InstantHMR 默认） | NPU 2D + CPU InstantHMR FP32 | 13.85 fps（1080p 含写视频）；pose3d 48.26 ms，total 68.51 ms | 8 tracker + head 全 929 帧；yaw ±180° | 单目根 z 漂到 3.27 m；远距离小目标失效；权重 CC BY-NC | **当前主线** |
| 3D 主线 + NPU/CPU 重叠调度（`--overlap-npu`） | NPU 2D + NPU FaceMesh（隐藏）+ CPU InstantHMR | 同配置 120 帧 A/B 11.73→**18.19 fps**（1.55×）；全片 929 帧 **18.31 fps** / 50.73 s | 同现有 3D 求解器 | 输出范围/表情与串行等价；`total` 中位 51.06 ms（pose3d 48.95 ms） | **已接入 + 单测** |
| InstantHMR medium-commercial | CPU FP32 | 网络 34.3 ms + body 9.2 ms（顺序 50.2 ms；含预处理 52.4 ms） | 未接入 3D 求解器 | 相对默认骨架 0.1274 m；权重可商用（SAM License） | **商用 CPU 备选（未接入）** |
| InstantHMR 默认 XINT8 | CPU XINT8 | 111.8 ± 2.0 ms（纯模型） | — | 相对骨架 0.1289 m；根平移差 0.903 m；绝对 joints_cam 0.931 m | **不可用** |
| InstantHMR medium-commercial XINT8 | CPU XINT8 | 63.1 ± 1.3 ms（纯网络） | — | 相对骨架 0.5746 m；平移差 2.809 m | **不可用** |
| RTMW3D-X | CPU FP32 | 128.1 ± 10.0 ms | 133 点 3D，无 camera translation | z 约 ±0.2 m（推断）；需外部估 scale/depth | **未接入** |
| RTMW3D-X XINT8（5 变体） | CPU / NPU | CPU 82.9–213.0 ms；NPU 编译 164.8 s，运行超时 | — | body-17 2D 误差 76–117 crop px；DPU timeout 30 s | **不可用** |
| 3D NPU（任意） | XDNA1 NPU | — | — | 尚无可用结果 | **未跑通** |

### 4.7 正确性与回归测试

- `xdna1-mocap` 最终单测：**46/46 通过**（`python -m unittest discover -s tests`），覆盖 2.5D 标定、全身门控、3D 预处理、旋转/原点/脚锁、主角筛选、OSC 编码、NPU-first/CPU 回退、重叠调度观察/处理等价性等。
- 公开视频结果由 CLI 直接产出：`docs/data/adowa_3d_v3.json`、`docs/data/kettlebell_cal_summary.json`、`docs/data/adowa_3d_trace.json`、`docs/data/npu_overlap_summary.json`。

---

## 5. 讨论

### 5.1 XDNA1 能做什么、不能做什么

本次实测支持的工程结论：

1. **适合**：静态 batch=1、ops 简单的 CNN INT8 视觉模型（SESR、YOLOv8n-pose），输入按 Q 节点 scale/zp 正确预处理时，数值与 CPU XINT8 高度一致，延迟 2.9–11.6 ms，能显著降低 CPU 占用并避免 GPU 竞争。
2. **不适合（当前 1.30.0/voe 1.9.0 + 4×4 overlay）**：
   - 含 `PReLU`/`Expand` 的模型（Face Mesh）：原图被切碎、跨 EP 量化误差累积，精度从 3.63 px 恶化到 30.77 px，速度还慢于 CPU。把 per-channel PReLU 代数重写为 depthwise Conv 后 NPU 可跑（6.51 px，13.81 ms），但仍比 CPU FP32（2.26 ms）慢约 6×。
   - 权重动态范围大的 per-tensor PTQ 模型（BlazePose GHUM）：BN 折叠后单 Conv 张量 `maxabs/rms` 最高 73.6，per-tensor int8 权重单独就造成 119 px / 1.21 m 误差；即使权重保持 FP32，73 层 per-tensor uint8 激活仍造成 7.8–8.1 px / 0.16–0.22 m。per-channel 权重在 XDNA1 NPU 上被 Quark 拒绝或运行错误（379 MB xmodel、17.5 ms），残差/分组拆分无法突破激活量化地板。
   - 含注意力/MatMul 的 transformer 类模型（InstantHMR）：FP32 直送完全 CPU fallback；量化后即使编译出 xmodel，精度或运行（DPU timeout）不过关。
   - 大型模型（RTMW3D-X XINT8 xmodel 152.6 MB）：即使编译出 9 个 IPU 子图，运行时仍在首个 DPU 子图 30 s 超时；结合日志中 `matmul-fix` 不支持与 9 子图切分，需进一步拆分/降分辨率/换量化策略才能定位。
   - 其他已知约束（来自 `ignite-xdna` 决策记录）：batch>1 会静默只写 slot 0；每通道 weight scale 可能导致整图回退 CPU；head-cut 后 float 尾节点会让整图回退；transformer/attention 不在 1.x 运行时支持范围。

### 5.2 为什么 3D 量化比 2D 脆弱

- InstantHMR 的 70 点 3D 输出依赖 `mhr_params`（204 维姿态参数）与 `cam_trans`（3 维根平移）的精细回归；Quark 默认 XINT8 把 LayerNorm、Softmax、MatMul、GELU/Erf、ReduceL2 等全部纳入量化，`mhr_params` 最大差 1.9–4.6、`cam_trans` 差 0.9–2.8 m。即使相对骨架误差有时仅 0.13 m，根平移与关节极值误差也会直接破坏 tracker 位置。
- RTMW3D-X 采用 SimCC 坐标分类：2D 位置由 576/768 个 bin 的 argmax 决定，输出 logits 本身数值小（均值 max 约 0.68）且分布尖锐，8-bit 量化引入的噪声淹没了峰值差异，导致 argmax 跳变 76–165 crop px。即使只量化 Conv 或排除 MatMul，卷积特征量化误差仍足以破坏空间峰值，说明需要对 SimCC 尾部/特征层做更细粒度的混合精度保留，而不是简单全量化或粗粒度排除。
- 这解释了为什么在 XDNA1 上“YOLOv8 2D 姿态先跑通”不等于“3D 姿态也能直接量化跑通”。BlazePose GHUM 进一步证明即使换成纯 CNN、无 transformer 的 3D 模型，XDNA1 当前仅支持 per-tensor 权重的限制仍会使 BN 折叠后的权重动态范围与 per-tensor 激活量化共同卡死精度；而 FP32 CPU（2.53 ms）反而比 NPU XINT8（4.63 ms）更快。

### 5.3 VRChat 应用层含义

- 当前已验证配置在 1080p 视频上串行 13.85 fps，开启 `--overlap-npu` 后 18.31 fps（约 54.6 ms/帧），离 30 fps（33.3 ms）仍有差距；瓶颈仍在 CPU 3D（pose3d ≈49 ms）。若必须上 30 fps，方向是降低 3D 输入分辨率/跳帧插值/更轻模型，或继续探索可用的 NPU 3D 路径；重叠调度已把 NPU 前端时间几乎完全隐藏，是当前不改模型前提下最直接的吞吐提升。
- 由于 3D 推理在 CPU、2D 在 NPU、面捕默认在 CPU，**GPU 完全留给 VRChat**，满足最初“不争 GPU”的核心诉求；代价是 CPU 单核/多核负载增加，长时间 30 fps 运行的温升与降频尚未系统测试。CLI 已实现 NPU-first 自动回退（`--pose/face/pose3d-provider auto`），在结果 JSON 中记录 `requested_provider`、实际 `provider` 与 `fallback_reason`，NPU 异常时自动退 CPU 而不中断 VRChat 输出；详细策略见 `docs/NPU_FIRST_POLICY.md`。
- 3D 模式对人物像素高度有要求（本测试有效约 443–1002 px；远距离 43–169 px 小框失效），VRChat 常见 1.5–3 m 机位下应保证人物占画面高度足够，并优先使用固定/少动镜头。
- 膝/肘旋转占位、脚部旋转有限、跳跃无法捕捉、单目根深度漂移是当前影响 VRChat 观感的主要问题，需要在后续迭代中补齐。

---

## 6. 局限性与有效性威胁

1. **无真实 3D 动捕真值**：所有 3D 精度数字均为模型间一致性（InstantHMR FP32 作为参考 / RTMW3D-X FP32 作为参考），**不是** PA-MPJPE/MPJPE 绝对精度；不能直接与论文中 H3WB/3DPW/EMDB 数字对比。
2. **模型对比中的预处理差异**：默认 InstantHMR（224，CLIFF 归一化公式）与 medium-commercial（288，v1.1 1.44× 裁剪 + 焦距 CLIFF）使用各自官方预处理；两者的 0.1274 m 差异包含网络结构、分辨率和预处理差异，不能全部归因于模型容量。
3. **单视频/单受试者**：Adowa 为单个儿童舞者，Kettlebell 为单个成人；光照、服装、肤色、体型、机位距离与成年用户全身场景均未覆盖。量化校准集（48 帧）全部来自 Adowa，存在域偏差。
4. **计时方差**：CPU 计时受频率/后台负载影响；同一模型在不同会话记录到约 10%–50% 波动（如默认 InstantHMR FP32 在 48–57 ms，旧 XINT8 111.8 vs 早期 115.8–210 ms）。本文以空闲状态 3×20 次测试为主，但仍非严格实时系统基准；未报告多日/热稳定后的均值和置信区间。
5. **端到端吞吐统计包含不同模式**：串行 Adowa 13.85 fps 包含写标注 mp4 的开销；`--overlap-npu` 的 18.31 fps 为 `--dry-run` 不写视频的全片实测；两者都未在 VRChat 同时运行的负载下测量，也未测长时间热稳定后的降频。摄像头 29.8 fps 受限于 30 fps 摄像头。重叠调度使用单 worker 线程，若未来加入第二个 NPU 模型或写视频任务，需重新评估线程竞争。
6. **3D NPU 失败原因部分未闭环**：RTMW3D-X DPU timeout 的具体硬件/编译器根因未定位（可能是超大 xmodel/子图、不支持的算子切分或内存问题）；InstantHMR XINT8 NPU 编译未完成；未测试其他版本 VitisAI/Quark、其他 xclbin 或分割部署。
7. **VRChat 客户端未实机验证**：OSC 包格式与发送逻辑有单测和 UDP 收包记录，但未接入真实 VRChat Avatar 校准 tracker 偏移、全身 IK 表现和表情观感；面捕仅 16 键几何映射，不覆盖完整 Unified Expressions/ARKit 52 键。
8. **许可风险**：默认 InstantHMR 权重 CC BY-NC 4.0 仅限非商用；medium-commercial 权重 SAM License 需逐条核对；RTMW3D-X 上游权重许可未做专项法律审计；视频为 CC BY-SA 4.0，衍生数据/图片分发需署名并相同方式共享。

---

## 7. 可复现性与资产清单

### 7.1 公开仓库

| 仓库 | 用途 | 最新 commit（本报告前） |
|---|---|---|
| `xdna1-pose` | YOLOv8n-pose NPU 解码/封装 | `e6bb1e7` |
| `facemesh-xint8` | Face Mesh 推理与 468 点工具 | `d13add2` |
| `vrc-osc-bridge` | VRChat OSC Tracker/表情协议 | `c7e6f68` |
| `xdna1-mocap` | 2D/2.5D/3D 总流水线、求解器、CLI、测试、文档 | `e1e0f17` + 本报告提交 |

GitHub：`https://github.com/4prilrain/<repo>`。

### 7.2 本报告新增资产

- `docs/EXPERIMENT_REPORT.md`：本报告。
- `docs/data/adowa_3d_v3.json`、`adowa_3d_trace.json`：Adowa 929 帧最终摘要与逐帧 box/hip/tracker 轨迹（由 CC BY-SA 4.0 视频 Adowa Dance 01 派生，署名 Quami43，衍生数据按 CC BY-SA 4.0 共享）。
- `docs/data/kettlebell_cal_summary.json`：Kettlebell 2.5D 最终摘要。
- `docs/data/instanthmr_summary.json`：InstantHMR 系列 16 帧量化精度与延迟汇总（便于核对正文表格）。
- `docs/data/rtmw3d_quant_summary.json`：RTMW3D-X 各量化变体汇总。
- `docs/data/blazepose_npu_summary.json`：BlazePose GHUM full 量化各方案（per-tensor/per-channel/权重裁剪/残差拆分/分组拆分）16 帧误差、延迟与产物尺寸汇总。
- `docs/data/npu_overlap_summary.json`：NPU pose/CPU 3D 重叠调度 120 帧受控 A/B 与全片 929 帧数据（含等价性校验）。
- `docs/ROADMAP.md`：项目定位（只补空白，不重复造轮子）、非目标、三个空白与下一步优先级。
- `docs/NPU_FIRST_POLICY.md`：NPU-first 组件分工、自动回退规则、BlazePose/FaceMesh/MiDaS 负结果与 CLI 验证记录。
- `docs/figures/`：`fig1_pipeline.png`、`fig2_latency.png`、`fig3_quant_accuracy.png`、`fig4_adowa_trace.png`、`fig5_kettlebell_scale.png` 及 `generate_figures.py`（README 说明数据来源）。

### 7.3 本地脚本与日志（不在仓库）

- 模型/量化脚本：`D:\RyzenAI-Test\ref\models3d\`（`eval_instanthmr_mc.py`、`eval_mc_xint8.py`、`eval_instanthmr_default.py`、`eval_rtmw3d_xint8.py`、`summarize_instanthmr.py`、`summarize_rtmw3d.py`、`quantize_instanthmr.py`、`quantize_rtmw3d*.py`、`test_rtmw3d*.py` 等；BlazePose 相关 `blazepose\prep_blazepose.py`、`make_calib.py`、`quantize_blazepose*.py`、`sweep_clip.py`、`splitN_model.py`、`split_hybrid.py`、`split_channels.py`、`sim_weight_quant.py`、`sweep_exclude2.py`；FaceMesh 相关 `models_face\exp_face_*.py`；MiDaS 相关 `models3d\depth\quantize_midas.py`、`eval_midas.py`）。
- 日志：`D:\RyzenAI-Test\live\eval_*.log`、`quantize_*.log`、`rtmw3d_npu*.log`、`summarize_*.log`、`blazepose_*.log`、`quantize_midas.log`、`midas_npu.log`。
- 视频/抽帧：`D:\RyzenAI-Test\ref\videos\`，抽帧图 `D:\RyzenAI-Test\live\adowa_3d_contact.jpg`、`video_contact_kettlebell_cal.jpg` 等（不进入仓库）。

### 7.4 复现命令

**3D 公开视频（Adowa 主验证）**

```powershell
$env:PYTHONPATH = "<repo>\xdna1-mocap\src;<repo>\xdna1-pose;<repo>\facemesh-xint8;<repo>\vrc-osc-bridge\src"
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\adowa_dance_01.webm `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose --pose-cache-key xdna1_pose_v1 `
  --pose3d-model D:\RyzenAI-Test\ref\models3d\instanthmr_fp32_static.onnx --pose3d-provider cpu `
  --no-face --no-face-blob --dry-run --smooth 0.6 --frames 0 `
  --out D:\RyzenAI-Test\live\adowa_3d_v3.json
```

**3D + NPU/CPU 重叠调度（`--overlap-npu`，2026-12-18 实测 18.31 fps）**

```powershell
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\adowa_dance_01.webm `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose --pose-cache-key xdna1_pose_v1 `
  --face-model D:\RyzenAI-Test\models_face\face_landmark_preluconv_xint8.onnx `
  --face-provider npu --face-cache-dir D:\RyzenAI-Test\cache_face `
  --pose3d-model D:\RyzenAI-Test\ref\models3d\instanthmr_fp32_static.onnx --pose3d-provider auto `
  --pose3d-cache-dir D:\RyzenAI-Test\cache_face --pose3d-cache-key xdna1_instanthmr_v1 `
  --overlap-npu --dry-run --frames 0
```

**2.5D 公开视频（Kettlebell）**

```powershell
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\kettlebell_waiters_squat.webm `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose --pose-cache-key xdna1_pose_v1 `
  --no-face --no-face-blob --dry-run --body-calib 60 --smooth 1 --frames 0 `
  --out D:\RyzenAI-Test\live\kettlebell_cal_summary.json
```

**3D 量化/延迟汇总与单测**

```powershell
D:\RyzenAI-Test\venv312\Scripts\python.exe D:\RyzenAI-Test\ref\models3d\summarize_instanthmr.py
D:\RyzenAI-Test\venv312\Scripts\python.exe D:\RyzenAI-Test\ref\models3d\summarize_rtmw3d.py
$env:PYTHONPATH = "<repo>\xdna1-mocap\src;<repo>\xdna1-pose;<repo>\facemesh-xint8;<repo>\vrc-osc-bridge\src"
python -m unittest discover -s <repo>\xdna1-mocap\tests
```

---

## 8. 结论与后续工作

**当前已验证可用配置**：YOLOv8n-pose（XDNA1 NPU，11.6 ms）→ 2D 姿态；InstantHMR 默认静态 FP32（CPU，约 48–57 ms）→ 3D 70 点 MHR → Pose3DSolver（8 tracker + head）；MediaPipe Face Mesh（CPU FP32 2.26 ms / XINT8 4.69 ms，或 preluconv NPU 13.81 ms 作为 NPU 负载）→ 16 个 Unified Expressions 参数；`vrc-osc-bridge` 输出 VRChat OSC。GPU 留给 VRChat。开启 `--overlap-npu` 后 NPU 前端与 CPU 3D 两阶段流水线重叠，Adowa 全片 929 帧从串行 13.85 fps 提升至 18.31 fps（120 帧受控 A/B 1.55×），输出与串行一致。项目只补 NPU-first 调度层、单目 3D→OSC 工程层和 XDNA1 失败边界，不重复已有模型/动捕软件/面捕体系。

**XDNA1 3D NPU 探索结论**：当前工具链（onnxruntime-vitisai 1.30.0 + voe 1.9.0 + Quark 0.11 + 4×4 overlay）下，InstantHMR 默认权重、InstantHMR medium-commercial、RTMW3D-X 三模型均未建立可用 3D NPU 路径；其中 RTMW3D-X 已推进到“补 Clip 后编译成功但运行 DPU timeout”，是后续若继续攻 NPU 3D 的最小复现案例。

**论文化下一步建议**：

1. **补真值基准**：在 3DPW/EMDB（InstantHMR 官方协议）或 H3WB（RTMW3D 协议）上测 PA-MPJPE/MPJPE，与本文的模型间一致性指标并列报告；避免把 cross-model 误差当绝对精度。
2. **扩大多受试者/机位协议**：成人/儿童、站立/深蹲/转身、1.5/2/2.5/3 m 距离、手持与固定机位；报告每个 tracker 的位置 jitter（mm/s²）与旋转漂移（°/s），而不仅是范围。
3. **实时端到端与 VRChat 客户端实测**：不写视频、只发 OSC 的纯实时帧率；用 VRChat 客户端或 VMC 记录运动到显示延迟；验证 tracker 编号/朝向/BlendShape 观感。
4. **针对 NPU 3D 的可发表路线**：把 3D 拆成“NPU 2D/backbone + CPU 小 head/SimCC 高精度尾部”的混合部署，或蒸馏对 INT8 鲁棒的小型 3D lifter；系统测量每层量化敏感度（本文的 Conv-only/排除 MatMul 结果说明粗粒度排除不够）。
5. **面捕补齐**：增加 52 ARKit / Unified Expressions 的 blendshape 回归头（训练或第三方模型），把几何 16 键基线替换为学习模型；同时评估没有 PReLU/Expand 的 NPU 友好 106/468 点人脸模型。
6. **3D 求解器完善**：膝/肘独立旋转（从 MHR 6D 旋转解码或骨向量构造）、脚部 yaw/pitch、跳跃模式（检测双脚同时离地时切换非地面锚定）、主角跟踪的相机运动补偿。

---

## 参考文献与来源

1. M. Adjel, K. Chalabi, V. Bonnet. **InstantHMR: Real-Time Human Mesh Recovery on Your Phone.** arXiv:2611.09195, 2026. <https://arxiv.org/abs/2611.09195>；代码 <https://github.com/Naturalpad-studio/InstantHMR>；权重 <https://huggingface.co/momolesang/InstantHMR>
2. T. Jiang, X. Xie, Y. Li. **RTMW: Real-Time Multi-Person 2D and 3D Whole-body Pose Estimation.** arXiv:2407.08634, 2024. <https://arxiv.org/abs/2407.08634>；ONNX 权重 <https://huggingface.co/Soykaf/RTMW3D-x>
3. YOLOv8n-pose XINT8 模型来源：<https://github.com/jdominick05/ignite-xdna>（含 XDNA1 部署决策记录）
4. MediaPipe Face Landmark ONNX 导出：<https://github.com/keijiro/FaceLandmarkBarracuda>
5. VRChat OSC Trackers 文档：<https://docs.vrchat.com/docs/osc-trackers>；VRChat Face Tracking / Unified Expressions：<https://docs.vrchat.com/docs/face-tracking>
6. Wikimedia Commons 测试视频：
   - `Double Overhead Kettlebell Waiters Squat.webm`，作者 Cavemantraining，CC BY-SA 4.0：<https://commons.wikimedia.org/wiki/File:Double_Overhead_Kettlebell_Waiters_Squat.webm>
   - `Adowa Dance 01.webm`，作者 Quami43，CC BY-SA 4.0：<https://commons.wikimedia.org/wiki/File:Adowa_Dance_01.webm>
   - `Karate, Hean Sandan.webm`，CC BY-SA 4.0：Wikimedia Commons
   - `Burpee How To.webm`，作者 Gyglim，CC BY-SA 3.0：Wikimedia Commons
7. AMD Quark 量化工具包（版本 0.11）与 onnxruntime-vitisai 1.30.0 + voe 1.9.0（本机实验环境）。

---

## 附录 A 术语表

| 术语 | 说明 |
|---|---|
| XDNA1 | AMD Ryzen AI NPU 架构（Phoenix/Hawk Point），本机 4×4 overlay，10 TOPS INT8 |
| XINT8 | AMD Quark 的 NPU 导向量化配置：uint8 激活 / int8 权重，通常 2 的幂次 scale、静态图 |
| DPU / IPU | XDNA1 推理子图类型；本机编译缓存显示 IPU 子图计数 |
| VitisAI EP | ONNX Runtime 的 VitisAI ExecutionProvider，将支持的子图编译为 xmodel |
| MHR70 | InstantHMR 使用的 70 点 Momentum Human Rig 关键点布局 |
| SimCC | 将关键点坐标分类为 576/768 个 bin 的坐标分类方法（RTMW/RTMW3D 使用） |
| PA-MPJPE / MPJPE | 对齐后平均关节位置误差 / 平均关节位置误差（3D 人体姿态论文常用指标） |
| Unified Expressions | VRChat 面部追踪参数命名体系（0–1 浮点权重） |
| OSC | Open Sound Control；VRChat 通过 UDP OSC 接收 tracker 与 avatar 参数 |

## 附录 B 图表与论文写作映射

| 编号 | 文件 | 建议论文位置 | 说明 |
|---|---|---|---|
| 图 1 | `figures/fig1_pipeline.png` | Method / System Architecture | NPU/CPU 分工与两条动捕支路 |
| 图 2 | `figures/fig2_latency.png` | Evaluation / Latency | 主要模型单帧推理延迟（对数坐标） |
| 图 3 | `figures/fig3_quant_accuracy.png` | Evaluation / Quantization | InstantHMR 与 RTMW3D-X 量化误差 |
| 图 4 | `figures/fig4_adowa_trace.png` | Results / 3D Video | Adowa 929 帧 hip 位置、yaw、主角框与脚高 |
| 图 5 | `figures/fig5_kettlebell_scale.png` | Results / 2.5D Calibration | 检测框尺度变化与框底-踝偏差（标定动机） |
| 表 2-1 | 正文 | Experimental Setup | 硬件与软件环境 |
| 表 3-1/3-2 | 正文 | Datasets & Models | 视频与模型来源/许可/校验值 |
| 表 4-1–4-5 | 正文 | NPU Microbench / Live | SESR、YOLO、FaceMesh 数据 |
| 表 4-6–4-8 | 正文 | 2.5D Results | Kettlebell 主结果与消融 |
| 表 4-9 | 正文 | 3D Results | Adowa 929 帧主结果 |
| 表 4-10–4-13 | 正文 | Quantization / NPU Evaluation | InstantHMR 与 RTMW3D-X 详细量化数据 |
| 表 4-14 | 正文 | Summary Comparison | 全配置横向对比 |