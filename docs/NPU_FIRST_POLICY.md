# NPU-first 执行策略与回退边界

目标：在 Ryzen 7 7840HS（XDNA1，4×4 Phoenix）上尽可能把推理放到 NPU，只有当 NPU 完全不可用或没有可用精度的 NPU 路径时，才退到 CPU/GPU；GPU 始终留给 VRChat。

## 1. 当前组件分工（已实测）

| 组件 | NPU 状态 | NPU 实测 | CPU 实测 | 当前策略 |
|---|---|---|---|---|
| YOLOv8n-pose 2D | **可用** | 11.60 ms（640×640，纯模型）；摄像头端到端中位 11.25 ms | CPU XINT8 42.51 ms | **优先 NPU**；失败自动 CPU |
| FaceMesh 468 | 需 `*preluconv*.onnx` 模型才可用 | 13.81 ms（preluconv XINT8；460 crop 误差均值 6.51 px / p95 12.16 / max 20.11；presence 36.5） | FP32 2.26 ms；XINT8 4.69 ms，误差 3.63 px | `--face-provider auto` 仅对 preluconv 模型尝试 NPU，否则 CPU；`npu` 失败自动 CPU |
| InstantHMR 3D (MHR70) | **无可用路径** | FP16/FP32 直送 VitisAI 实际 CPU fallback；Quark XINT8 `joints_cam` MAE 0.93 m；NPU 编译 18+ 分钟无有效 xmodel | FP32 48.26 ms（流程中位），13.85 fps 全片 | 固定 CPU FP32；`--pose3d-provider npu/auto` 直接回退 CPU 并在摘要中写明原因 |
| RTMW3D-X 3D | **不可用** | XINT8 编译 164.8 s / 152.6 MB xmodel / 9 IPU 子图，运行 DPU timeout 30 s | FP32 128.1 ms，无 camera translation | 不接入 |
| MiDaS-Small 深度 | **可运行但未接入** | 18.36 ms；与 FP32 相关 0.968（raw_check）/ 0.844（Adowa frame300），MAE 43.2 / 110.6（线性拟合） | FP32 20.96 ms | 仅作为后续单目深度/几何 lifting 研究储备，未接入主链 |
| BlazePose GHUM full 3D | **不可用** | per-tensor XINT8 4.63 ms，但 16 帧误差 50.70 px / 0.78 m；per-channel 17.50 ms、xmodel 379 MB 且输出错误 | FP32 2.53 ms；per-channel CPU XINT8 8.15 px / 0.18 m（仍受 activation 量化限制） | 路线关闭，详见 §3 与 `docs/data/blazepose_npu_summary.json` |

## 2. CLI 的 NPU-first 与自动回退

`xdna1_mocap` 三个 provider 参数都支持 `auto`：

- `--pose-provider auto`：先尝试 NPU（含 `warmup(2)`）；任何构造/编译/运行异常都会打印 `NPU unavailable (...); falling back to CPU` 并在结果 JSON 的 `pose` 段写入 `requested_provider`、`provider`、`fallback_reason`。即使显式写 `--pose-provider npu`，不可用时也按“仅当完全不可用时退 CPU”的规则回退。
- `--face-provider auto`：只有当模型文件名包含 `preluconv`（即已把 23 个 per-channel PReLU 代数重写为 NPU 可执行子图的 `face_landmark_preluconv_xint8.onnx`）时才走 NPU；原版 `face_landmark_barracuda.onnx` 会直接选择 CPU 并在 `fallback_reason` 说明原因。`preluconv` 模型使用独立 cache key `facemesh_preluconv_v1`。
- `--pose3d-provider auto` 或 `npu`：因为 InstantHMR 没有可用精度的 NPU 路径，会直接加载 CPU FP32，并在 `pose3d.fallback_reason` 写入原因，不做无意义的 18 分钟编译尝试。
- 实际运行后看摘要 JSON：
  - `pose.provider == "npu"` / `face.provider == "npu"` 表示 NPU 生效；
  - `fallback_reason` 为 `null` 表示未回退；非空时为具体异常或策略原因。

推荐命令（NPU-first 自动回退）：

```powershell
python -m xdna1_mocap --camera 0 `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider auto --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose `
  --face-model D:\RyzenAI-Test\models_face\face_landmark_preluconv_xint8.onnx `
  --face-provider auto --face-calib 30 `
  --pose3d-model D:\RyzenAI-Test\ref\models3d\instanthmr_fp32_static.onnx `
  --pose3d-provider auto --dry-run
```

如遇 NPU 子图/驱动异常，可改用 CPU 面捕（精度更高、耗时更低）：把 `--face-model` 换成 `face_landmark_barracuda.onnx`，`--face-provider cpu`。

## 2.5 NPU/CPU 重叠调度（`--overlap-npu`）

在“尽量把负载放 NPU、GPU 留给 VRChat”的前提下，当前 3D 不可 NPU 化，但 NPU 前端（YOLOv8n-pose、preluconv FaceMesh）与 CPU 3D（InstantHMR）可以并行：

- `MocapPipeline.observe_frame(frame)` 只做 NPU 前端（pose + face detect），不依赖表情/校准状态；`process_frame(frame, observation=obs)` 在主线程完成表情/校准 + CPU 3D + solver + OSC。
- CLI `--overlap-npu` 用单 worker 线程预取下一帧 `observe_frame`，主线程同时处理当前帧 CPU 部分，帧序一一对应。读帧与标注/写视频仍在主线程。
- 实测（Adowa 120 帧，同配置 NPU pose + NPU preluconv FaceMesh + CPU InstantHMR）：串行 11.73 fps → 重叠 **18.19 fps（1.55×）**；全片 929 帧 18.31 fps、929/929 `full_body_3d`；tracker 范围与末帧表情与串行逐项一致。数据见 `docs/data/npu_overlap_summary.json`，报告 §4.5.5。
- 建议：VRChat 实时运行时默认开启 `--overlap-npu`；面捕若追求单帧最低延迟可用 CPU 原版（2.26 ms），若追求 NPU 占比/统一 NPU-first 策略可用 preluconv NPU（其耗时被 CPU 3D 隐藏）。

## 3. 为什么 BlazePose 也走不通（XDNA1 量化实测）

模型：MediaPipe BlazePose GHUM full `pose_landmarks_detector_full.onnx`（Apache-2.0，输入 `[1,256,256,3]` NHWC RGB `[0,1]`；输出 33 点 2D + 33 点 hip-centred 米制 world landmarks）。16 帧 Adowa 评估，全部与同一模型 FP32 CPU 输出比较（详见 `docs/data/blazepose_npu_summary.json`）：

| 方案 | lm xy MAE (px) | world MAE (m) | 延迟/成本 | 结论 |
|---|---:|---:|---|---|
| FP32 CPU（参考） | 0 | 0 | 2.53 ms 中位 | 基准 |
| **per-tensor XINT8（NPU 兼容）** | **50.70** (p95 98, max 126) | **0.783** (p95 1.41, max 1.71) | NPU 4.63 ms；编译 12 s；xmodel 10.2 MB | 精度报废 |
| 仅 per-tensor 量化权重 + FP32 激活 | 119.01 | 1.212 | — | 权重动态范围是首要杀手 |
| 仅 per-channel 量化权重 + FP32 激活 | 3.78 | 0.054 | — | 证明权重必须 per-channel |
| 仅 int8 激活（73 个 Conv 权重全 FP32，默认标定） | 7.81 | 0.160 | — | 即使权重完美，activation 量化仍剩 ~8 px / 0.16 m |
| 仅 int8 激活（MinMax 标定） | 8.06 | 0.215 | — | 同上 |
| CPU per-channel XINT8（MinMax） | 9.97 | 0.221 | CPU-only | NPU 不支持 |
| CPU per-channel XINT8（默认标定） | 8.15 | 0.182 | CPU-only | 最好的量化结果仍低于可用线 |
| **per-channel XINT8 → NPU** | 31.69 | 0.591 | 编译 589 s；xmodel 379 MB；NPU 17.50 ms | 输出与 CPU 量化模型不一致，不可用 |
| 权重裁剪 `k×rms`（k=2/5/20）+ per-tensor | 6.3 / 30.8 / 76.0 | 0.148 / 0.407 / 1.140 | — | 裁剪前 FP32 误差已达 0.6–6 m，离群权重不可剪 |
| 多级残差权重拆分（2/3/4 层，每层 per-tensor） | 14.59 / 12.97 / 15.54 | 0.220 / 0.247 / 0.272 | 2–4× Conv 数 + 额外 Add 量化 | 权重修复到 ~0，但量化 Add 节点把误差顶在 activation 地板 |
| 输出通道分组拆分（2/4/8 组 + Concat/Gather） | 55.2 / 51.4 / 66.5 | 0.716 / 0.610 / 0.686 | 与残差拆分同量级 | 不比残差拆分好 |

关键结论：

1. XDNA1 的 NPU 路径（`enable_npu_cnn=True`）只接受 per-tensor 权重；Quark 直接拒绝 `per_channel=True`，强行折 bias 后编译出的 per-channel xmodel 也会算错。
2. 该模型由 TF BatchNorm 折叠而来，单个卷积张量内 `maxabs/rms` 最高 73.6；per-tensor int8 权重步长把大量小权重压成 0，单纯靠剪枝/残差/分组都无法在 NPU 上同时满足精度和结构约束。
3. 即使权重精度完美，73 层 per-tensor uint8 activation 量化本身就会造成约 7.8–8.1 px / 0.16–0.22 m 误差，已接近 per-channel CPU XINT8 的总误差；要再降只能做 QAT 或引入每通道 activation 量化，均不在当前 XDNA1 PTQ 工具链能力内。
4. 速度上 BlazePose full FP32 CPU 只需 2.53 ms，比 NPU per-tensor XINT8 的 4.63 ms 还快，因此即便精度勉强可用也没有性能收益。

## 4. 其他已排除/保留项（同一政策下）

- **FaceMesh 原版 NPU**：30.77 px 误差（PReLU/Expand 跨 EP 量化累积），不可用。
- **FaceMesh preluconv NPU**：精度 6.51 px 可用，但 13.81 ms 慢于 CPU FP32 2.26 ms；按“尽量 NPU”政策仅在用户明确传 `--face-provider auto/npu` + preluconv 模型时启用，失败回退 CPU。
- **InstantHMR**：NPU/量化全部不可用，CPU FP32 是准确 3D 主链唯一的后端；默认权重 CC BY-NC 4.0，商用请换 medium-commercial（SAM License）。
- **MiDaS-Small**：NPU 可运行且精度相对可用（相关 0.968/0.844），但仅输出 256×256 相对逆深度，尚未做 2D→3D lifting 与尺度标定；保留为后续全 NPU 3D 研究项，不进入主线。
- **GPU**：全链路不使用 CUDA/DirectML，留给 VRChat。

## 5. 验证

- `tests/test_cli_fallback.py`：覆盖 CPU 请求不触碰 NPU、NPU 成功无回退、`auto`/显式 `npu` 异常时回退 CPU 并返回原因。
- `tests/test_overlap.py`：覆盖 `observe_frame` 只调用一次前端、`process_frame(observation=...)` 不重复调用 pose/face，以及与串行路径 tracker 模式/表情/发送消息数一致。
- 实机一次性验证（`--image` 单帧 dry-run）：
  - `--pose-provider auto` 无 `--xclbin` → `provider: cpu` + `fallback_reason: FileNotFoundError...`；带 xclbin/cache → `provider: npu`、`fallback_reason: null`、warmup 12.73 ms。
  - `--face-provider auto` + 原版模型 → `provider: cpu` + `fallback_reason: face model is not NPU-compatible...`；+ preluconv 模型 → `provider: npu`、`fallback_reason: null`、warmup 14.09 ms。
  - `--pose3d-provider auto` → `provider: cpu` + `fallback_reason: InstantHMR has no validated NPU path...`，20 帧 Adowa 全部 `full_body_3d`。
- 回归：`python -m unittest discover -s tests` → 46/46 通过。