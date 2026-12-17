# Roadmap 与项目边界

> 原则：**只补现有项目之间的空白，不重复发明已经有成熟方案的东西。**
> 本文件用于约束后续所有提交：每一行代码都必须落在下面的“我们做”列，而不是“已有项目做”列。

## 1. 我们做什么、不做什么

| 能力 | 成熟项目 / 标准（直接复用，不重造） | 本项目（xdna1-mocap）只做 |
|---|---|---|
| 2D/3D 姿态模型 | YOLOv8n-pose (XINT8)、RTMPose / RTMW3D、MediaPipe BlazePose、InstantHMR | 只做模型选择、静态化、量化实测与**失败边界记录**；不训练、不改网络结构 |
| 人脸网格模型 | MediaPipe Face Mesh、OpenSeeFace | 复用 468 点 ONNX；只记录 XDNA1 量化精度边界；不做新面捕模型 |
| VRChat 面捕协议 | VRCFaceTracking (VRCFT)、VRChat `/tracking/face/v1` 102 字节 blob | 实现 468 点 → Unified Expressions **最小可用子集** 的 blob 输出；不重写 VRCFT/表情体系 |
| VRChat 身体追踪协议 | VRChat 官方 OSC Trackers（`/tracking/trackers/<id>/{position,rotation}`） | 把单目 3D 输出变成合法 trackers 消息；不发明协议 |
| 通用动捕应用/UI | XR Animator、HIROMEIRO、VSeeFace、VTube Studio | **不做**通用 UI、直播软件或驱动；只做无界面 CLI/库，供 VRChat 使用 |
| 推理运行时与量化工具 | ONNX Runtime VitisAI EP、AMD Quark、Vitis AI、AMD Ryzen AI CVML Library | 不写量化编译器；只做 NPU-first 调度、回退策略、精度/延迟基准 |
| 单目 3D 人体估计 | InstantHMR 等 HMR 模型 | 不重新发明 3D lifting；补“单目 3D → VRChat tracker 工程层”的校准、平滑、根节点锚定、foot lock、跳变门控 |

## 2. 三个空白（项目存在理由）

### 空白 A：XDNA1 特定的 NPU-first 异构调度与回退策略
现有 VRChat 单摄方案（XR Animator / HIROMEIRO）依赖 MediaPipe + GPU/浏览器或未针对 AMD XDNA1 优化；VRChat 本身占 GPU，因此需要把可量化的前端放到 NPU、把无法量化的 CPU 3D 与 NPU 前端**并行编排**，并明确每一段在什么条件下回退。

- 已完成：`--pose-provider/--face-provider/--pose3d-provider {auto,npu,cpu}`，逐段记录 `requested_provider / provider / fallback_reason`（commit `bd4090d`）。
- 已完成：`observe_frame()` + `--overlap-npu` 两阶段流水线：worker 线程预取下一帧 NPU pose/face，主线程并行执行当前帧 CPU InstantHMR + solver + OSC（Adowa 120 帧同配置 A/B：**11.73 → 18.19 fps，1.55×**；全片 929 帧 **18.31 fps / 929 帧 `full_body_3d`**）。
- 待做：摄像头实时模式下的 `--overlap-npu` 稳定性/延迟验证；队列积压时丢帧策略（保证 VRChat 端只消费最新帧）。

### 空白 B：单目 3D → VRChat OSC trackers 工程层
模型只给出相机系关节点/根平移，离 VRChat 可用的 8 点 tracker 还差校准、地面锚定、朝向、足锁和抗抖动。

- 已完成：`pose3d.py` + `trackers.py`/`solver3d.py`，70 关节 MHR ↔ COCO 映射、body 标定、`foot_lock`、`anchor_origin`、`max_turn_deg_per_frame`、`root_outlier_dist_m`；Adowa 929 帧含转身/背对/机位变化全部输出 `full_body_3d`。
- 已完成：公开视频（Kettlebell 2.5D 526 帧、Adowa 3D 929 帧、空手道小目标失败样本）可复现验证脚本与数据。
- 待做：更多机位变化/人物旋转公开视频的定量鲁棒性测试（jitter、足底穿地/悬空、转身丢锁率）；VRChat 客户端内验收（tracker 显示、漂移、校准与恢复）。

### 空白 C：XDNA1 可复现精度/延迟边界（含负面结果）
官方文档只给“支持列表”，缺少 7840HS/XDNA1 上真实量化误差与可用性的公开记录；这块是论文与后来者最需要的数据。

- 已完成：YOLOv8n-pose NPU 11.6 ms（CPU XINT8 42.5 ms，3.66×）；FaceMesh 原版 NPU 不可用（30.77 px）；`preluconv` 恒等式改写后 NPU 可用（6.51 px，13.81 ms）但慢于 CPU FP32（2.26 ms）；MiDaS-Small NPU 18.36 ms（与 FP32 相关 0.968）；BlazePose full XINT8 报废 + 多种补救量化变体均不可用；InstantHMR / RTMW3D-X XINT8 不可用。详见 [EXPERIMENT_REPORT.md](EXPERIMENT_REPORT.md)。
- 待做：把已有关键汇总 JSON 与失败日志统一归档到 `docs/data/`，保证每张论文图可追溯到原始脚本/日志。

## 3. 明确不做（Non-goals）
- 不训练/微调新的姿态、面捕或深度模型；不发布量化模型权重（仅脚本与哈希/数据）。
- 不做通用动捕桌面软件、GUI、虚拟形象渲染或 VMC 全协议实现。
- 不重写 VRCFaceTracking 模块体系或完整 Unified Expressions 142 键映射。
- 不追求 7840HS/NPU 上跑通 3D 模型（InstantHMR/RTMW3D/BlazePose 的 NPU 路径已被实测关闭；除非出现新的官方支持或新模型，不重复投入）。

## 4. 下一步优先级

| 优先级 | 事项 | 验收标准 |
|---|---|---|
| P0 | 摄像头实时 `--overlap-npu` 验证（30 fps 输入 + 头肩/近景构图） | 记录 fps、端到端延迟、丢帧/回退；确认与串行输出等价 |
| P0 | VRChat 客户端内端到端验收 | VRChat 打开 OSC，8 个 tracker + face blob 可见；记录漂移/校准/恢复步骤 |
| P0 | 机位/人物旋转鲁棒性公开视频补测 | 至少 2 段含转身或机位移动的 CC 许可视频；输出足锁/丢锁/jitter 统计并写入报告 |
| P1 | NPU 队列背压与最新帧语义 | 当 CPU 3D 慢于输入时，只处理最新帧，不积压延迟；OSC 保持稳定频率 |
| P1 | 可选 AMD Ryzen AI CVML 官方后端 | 仅当用户提供本地 SDK 且能在本机跑通 Face Mesh/Depth 时，作为可选依赖对比，不替换现有可复现路径 |
| P2 | 公开视频集与复现脚本 | 一条命令复现报告中的主表（不含版权视频/权重本体） |

## 5. 论文可用的空白陈述（待补实验后收敛）
> 现有单摄像头 VRChat 全身/面捕方案（XR Animator、HIROMEIRO、VRCFT 模块）以 GPU/通用 CPU 或 MediaPipe 为主，缺少面向 AMD XDNA1 NPU 的系统层设计、可复现的量化可用性边界，以及 NPU 前端与 CPU 3D 后端的异构重叠调度与回退证据。本文（项目）不提出新模型，而是在既有模型与 VRChat 协议之间补齐 NPU-first 调度层、单目 3D→OSC tracker 工程层，并公开失败边界与实测数据。