# 公开视频全身验证（Public Video Verification）

目标：不要求用户本人退到 2–2.5 m，用**许可合规、构图符合规则**的公开测试视频验证 `xdna1-mocap` 的 `full_body` 链路：2D COCO-17 → 8 点 tracker 2.5D 位置 → 全身门控 → 米制范围统计。测试日期：2026-12-17，Ryzen 7 7840HS / Windows 11 / XDNA1 NPU。

## 1. 测试视频与许可

- 文件：`Double Overhead Kettlebell Waiters Squat.webm`
- 来源：Wikimedia Commons  
  <https://commons.wikimedia.org/wiki/File:Double_Overhead_Kettlebell_Waiters_Squat.webm>  
  直链：<https://upload.wikimedia.org/wikipedia/commons/1/15/Double_Overhead_Kettlebell_Waiters_Squat.webm>
- 作者：Cavemantraining
- 许可：**CC BY-SA 4.0**（署名—相同方式共享）
- 规格：1280×720，25 fps，容器时长约 22.08 s，13,262,515 字节  
  SHA-256：`FAE1E0EC29D2EB87FB2313A5C4DCEB9C953C4A837C6F597B16805068E3583DE2`
- 帧数注意：Commons API 报 552 帧，OpenCV 实际解码 **526 帧**（差异来自容器/解码器），以实际处理的 526 帧为准。

为什么选它：固定机位、单人物、始终全身入镜（头顶到脚在画面内且不贴边），动作覆盖自然站立、过顶举壶铃、深蹲和弯腰提壶铃，能同时检验尺度稳定性和全身门控。画面无近景脸部，因此本轮加 `--no-face` 只验证姿态/全身 tracker 链路。

落选样本：同批下载的 `Burpee How To.webm`（Wikimedia Commons，CC BY-SA 3.0，作者 Gyglim，1280×720@29.97 fps）抽帧后发现存在镜头剪辑、特写和片尾 Wikipedia 卡，不满足“固定机位、全程全身”规格，未用于定量验证。

> 许可提示：视频文件只保存在本地测试目录，**不进入仓库**。如对外分发该视频、抽帧图或标注版衍生视频，必须保留作者 Cavemantraining、许可 CC BY-SA 4.0、来源链接，并注明做了标注/剪辑修改。

## 2. 运行命令

```powershell
$env:PYTHONPATH = "<repo>\xdna1-mocap\src;<repo>\xdna1-pose;<repo>\facemesh-xint8;<repo>\vrc-osc-bridge\src"
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\kettlebell_waiters_squat.webm `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu `
  --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose --pose-cache-key xdna1_pose_v1 `
  --no-face --no-face-blob --dry-run --body-calib 60 --smooth 1 --frames 0 `
  --out-video D:\RyzenAI-Test\live\video_annotated_kettlebell_cal.mp4 `
  --out D:\RyzenAI-Test\live\video_last_kettlebell_cal.jpg
```

`--smooth 1` 关闭 EMA，以便统计直接反映求解器输出；`--dry-run` 不开 UDP socket；`--body-calib 60` 表示用前 60 个全身检测帧做一次性身体标定。

## 3. 结果（526 帧，NPU pose）

| 指标 | 数值 |
|---|---|
| 实际解码/处理帧数 | 526 帧（1280×720，25 fps 源） |
| 总耗时 / 吞吐 | 15.412 s / **34.13 fps**（含 webm 解码、NPU 推理、求解、写标注 mp4） |
| pose 检出率 / 分数均值 | **100%**（526/526） / **0.9316** |
| 单帧中位耗时 | pose 19.68 ms，solve 0.09 ms，total 19.79 ms |
| tracker 模式 | `calibrating` 60 帧 + `full_body` **466 帧** |
| 8 个身体 tracker 覆盖率 | 各 466/526 帧（= 校准后帧的 100%） |
| head rotation / head position | 468 / 408 帧（部分帧鼻/眼可见度低于阈值，只省略 head） |
| 身体标定结果 | `meters_per_pixel=0.003889`，`ground_y_px=644.86`，`origin_x_px=640.0`，`torso_px=128.56`（60 帧躯干长度 p90），`samples=60` |

位置统计（米，`--smooth 1`，`Z` 全为 0）：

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

典型帧的 hip 高度（按标定几何换算，人物按约 1.75 m / 躯干 0.50 m 假设）：

| 帧 | 画面动作 | 模式 | hip Y (m) |
|---|---|---|---|
| 0 | 弯腰提壶铃 | calibrating | 0.66 |
| 30 | 起身中 | calibrating | 0.89 |
| 60 | 站姿持壶铃 | full_body | 1.03 |
| 78 | 自然站立 | full_body | 1.00 |
| 131 | 过顶举 | full_body | 1.05 |
| 210 | 过顶举+分腿 | full_body | 0.91 |
| 288 | 深蹲 | full_body | 0.53 |
| 367 | 站立举铃 | full_body | 1.03 |
| 498 | 弯腰放铃 | full_body | 0.75 |

这些值与人体动作逻辑一致：站立髋高约 1.0 m、深蹲降到约 0.53 m，且双脚 Y 不低于地面（着地脚为 0）。

## 4. 验证发现并修复的问题

1. **水平运动被抹掉（修复）**：初版求解器每帧把 X 原点设为当前髋部 `hip_x`，导致 8 点位置里 hip X 恒为 0、左右位移完全丢失。现改为固定画面中心 `origin_x = width × 0.5`，并在摘要中输出 X 范围；本片 hip X 恢复为 −0.218 … 0.078 m，深蹲分腿时脚 X 到 −0.78 … 0.25 m。
2. **逐帧按人物框高度缩放（修复）**：初版 `mpp = user_height_m / bbox_h`、地面 `y2 = 人物框底`。该视频首轮（未加标定）得到 hip Y 0.4646–1.1449 m、脚 Y 最高 0.4179 m，第 0 帧弯腰时髋反而 1.139 m——因为人物框包含地面阴影、举臂撑大框、深蹲缩小框（框高 285.5–644.5 px，CV 0.154），且阴影让框底比脚踝低 14–46 px。现新增 `BodyCalibrator`：收集 `--body-calib N` 个通过全身门控的帧，取躯干像素长度（肩中点到髋中点）的 **90 分位数** 估计 `meters_per_pixel`，用踝部中位数 + 0.05 m 脚踝高度冻结地面线，X 原点固定在画面中心。一个中间失败版本用 20 帧中位数过早采到弯腰帧（torso 仅 88.4 px → mpp 0.005654 → hip Y 0.62–1.57 m、chest 到 2.47 m），改为 60 帧窗口 + p90 后恢复正常。校准期间只发 head rotation、不发身体 tracker。
3. **前/后/左/右未解决（仍限制）**：单目 2.5D 仍假设 Z=0、身体旋转全 0；`--body-calib` 冻结尺度，因此人前后走向镜头或机位移动会尺度失真；需 3D lifter 或多相机。

## 5. 回归与产物

- 单元测试：**30/30 通过**（新增固定画面中心原点、固定几何覆盖、`BodyCalibrator` p90 标定与残缺身体拒绝、流水线身体校准门控等 5 项）。
- 本地产物（不入库）：`D:\RyzenAI-Test\live\kettlebell_cal_summary.json`、`kettlebell_cal_stderr.log`、`video_annotated_kettlebell_cal.mp4`、`video_last_kettlebell_cal.jpg`、`video_contact_kettlebell_cal.jpg`（抽帧含骨架与 hip 高度标注）。
- 尚未验证：实机摄像头全身构图（本机摄像头仅头肩入镜）、脸部/表情在该视频上的表现（本轮 `--no-face`）、VRChat 客户端内 FBT 对齐。

## 6. 3D 路线公开视频验证（2026-12-17）

2.5D 只覆盖固定机位、Z=0；为验证转身、背对、机位和距离变化，新增 InstantHMR + `pose3d.py` 3D 路线（`--pose3d-model`，CPU FP32），并用以下公开视频测试。

### 6.1 测试视频与许可

- **Adowa Dance 01.webm**（主验证）：Wikimedia Commons <https://commons.wikimedia.org/wiki/File:Adowa_Dance_01.webm>，作者 **Quami43**，许可 **CC BY-SA 4.0**，1920×1080@25 fps，OpenCV 实解 929 帧（约 37 s）。画面为单人（小男孩）在中央跳舞，含正面/背面/转身与手持机位变化；背景有围观人群和手机遮挡。视频仅本地保存，不入库；如分发抽帧或标注图需保留作者/许可/来源并注明修改。
- **Karate, Hean Sandan.webm**（负样本）：Wikimedia Commons，许可 **CC BY-SA 4.0**，640×480@25 fps，733 帧，固定远景空手道演示。用于检验远距离小目标。

### 6.2 运行命令

```powershell
$env:PYTHONPATH = "<repo>\xdna1-mocap\src;<repo>\xdna1-pose;<repo>\facemesh-xint8;<repo>\vrc-osc-bridge\src"
python -m xdna1_mocap `
  --video D:\RyzenAI-Test\ref\videos\adowa_dance_01.webm `
  --pose-model D:\RyzenAI-Test\models_ignite\yolov8n-pose\yolov8n-pose_cut_xint8.onnx `
  --pose-provider npu --xclbin D:\RyzenAI-Test\xclbins\phoenix\4x4_genuine.xclbin `
  --cache-dir D:\RyzenAI-Test\cache_pose --pose-cache-key xdna1_pose_v1 `
  --pose3d-model D:\RyzenAI-Test\ref\models3d\instanthmr_fp32_static.onnx --pose3d-provider cpu `
  --no-face --no-face-blob --dry-run --smooth 0.6 --frames 0
```

### 6.3 Adowa 结果（929 帧，最终版主角筛选）

| 指标 | 数值 |
|---|---|
| 总耗时 / 吞吐 | **67.07 s / 13.85 fps**（1080p 解码 + NPU 2D pose + CPU InstantHMR） |
| 单帧中位耗时 | pose 18.34 ms，pose3d 48.26 ms，total 68.51 ms |
| pose 检出率 / 分数均值 | 100% / 0.8784 |
| tracker 模式 | **929/929 帧 `full_body_3d`** |
| 覆盖率 | 8 个身体 tracker + head position/rotation 均 **929/929** |
| hip 位置范围 (m) | x −0.42…1.22，y 0.25…0.74，z −0.63…3.27 |
| 脚部 y 范围 (m) | 0.00…0.33（min 为地面锚定 0） |
| hip / chest yaw 范围 | −180.0°…+179.9°（覆盖正面、侧面、背对） |
| 主角框（全片 929 帧） | 框底 y2 ≥ 0.666×画面高度（全部为前景舞者区域），cx 0.24–0.70；抽帧联系表 16/16 骨架落在舞者身上，未见跳到围观者 |

最终抽帧图（16 帧，含 f000 正面、f232 侧倾、f348 背对、f580/f812 背对、f870 正面）在 `D:\RyzenAI-Test\live\adowa_3d_contact.jpg`，逐帧 box/hip/rotation 在 `adowa_3d_trace.json`，CLI 摘要为 `adowa_3d_v3.json`。这些本地图片/视频衍生帧不进入仓库。

### 6.4 3D 验证发现并修复的问题

1. **HMR 相机平移噪声导致骨架拉伸/压缩**：初版直接把 hip 绝对坐标当根节点，肢体随根平移缩放。现骨架改为 hip-relative，根节点只负责 x/z 平移，并做低通（alpha=0.4）+ 异常跳变门控（单帧 >0.25 m 或距上次 >1.0 m 时保持，10 帧后重捕获）。
2. **俯仰/手持导致垂直位置乱飘**：旧结果 hip y 最高到 2.32 m。现每帧以局部骨架最低脚踝为地面重建 y，`anchor_origin=True` 时用初始 12 帧水平中位锚定原点并令地面 y=0；修正后 Adowa hip y 0.25–0.74 m、脚底不低于 0（膝关节偶有 −0.005 m 数值）。
3. **多人场景选到围观者**：旧 max-score 选人大量跳到背景人群（框顶 y1≈0、框底 y2 450–580）。先后加入中心/面积/连续性先验后仍会因短暂漏检锁到画面边缘路人。最终实现：下三分之一前景先验（脚在画面下部）、中心先验（σ=0.22）、框大小、顶边/左右贴边惩罚、连续性门控（水平/垂直距离 ≤0.22 匹配）、5 帧丢失保持，以及丢失后只从“中心前景且高度 ≥15% 画面”的候选中重捕获。修复后全片框底 y2 ≥ 0.666H、抽帧 16/16 正确。
4. **远距离小目标失效（负样本结论）**：Karate Hean Sandan（640×480）人物框仅 43×108–70×169 px，InstantHMR `cam_trans` 发散到 z 7.7–12.5 m、x ±3.5 m，hip y 异常，输出不可用。结论：3D 路线要求人物像素高度充足（本次 Adowa 有效样本约 500–700 px），不能用于远景小目标。

### 6.5 3D 已知限制

- Adowa 机位手持移动 + 舞者前移导致根节点 z 漂到 3.27 m（舞者实际前移约 1 m），说明当前深度是单目相对估计、会随镜头运动和尺度歧义漂移，不能当卷尺精度；VRChat 固定机位下可用作相对位移。
- 膝盖/肘部 tracker 位置来自 MHR70，但旋转暂复用 hip/chest 朝向（占位）；脚部旋转范围较小，精细扭转未验证。
- 跳跃/腾空会被局部最低脚踝锚定强行压回地面（局部骨架无法区分起跳与地面抬升），属于已知限制。
- 3D 仍是 CPU FP32，未在 XDNA1 NPU 上跑通（见第 7 节）；InstantHMR 默认权重 CC BY-NC 4.0，仅非商用。

## 7. InstantHMR 的 XDNA1 NPU 评估（未跑通）

| 尝试 | 结果 |
|---|---|
| 原始 FP16 `instanthmr.onnx` → VitisAI | 纯 CPU fallback，无 NPU 子图 |
| 静态 FP32 `instanthmr_fp32_static.onnx`（1185 nodes）→ VitisAI | 编译约 352 s，生成 161 MB xmodel，但日志大量 `NO DPU Subgraph Create!`；输出与 CPU max diff=0、单次约 260.9 ms → 实际仍是 CPU fallback |
| Quark 默认 XINT8（`instanthmr_fp32_static_xint8.onnx`，42.18 MB，1794 Dequantize / 1058 Quantize / 317 Conv） | CPU 精度对比 8 帧：`joints_cam` 平均误差 **0.707 m**（p95 1.09，max 1.18）、`joints_2d` 约 12.6 px、shape maxdiff 0.60；CPU 延迟 FP32 115.8 ms → XINT8 210.1 ms（更慢）。精度不可用 |
| XINT8 → VitisAI NPU 编译（`test_instanthmr_xint8_npu.py`） | 运行 18+ 分钟未产出有效结果，缓存仅 4×4 xclbin 与 0 字节 `compiled.*.xmodel`，随后设备离线进程消失；无 NPU 延迟/精度数据，**不能宣称 XINT8 在 XDNA1 上跑通** |

结论：当前 XDNA1（10 TOPS INT8，4×4 Phoenix）上 InstantHMR 默认权重路线未建立可用 NPU 方案；3D 模式暂时走 CPU FP32（约 48 ms/帧）。

## 8. 备选 3D 模型实测（InstantHMR medium-commercial / RTMW3D-X）

### 8.1 InstantHMR medium-commercial（v1.1，可商用权重）

- 来源：Hugging Face `momolesang/InstantHMR`：`instanthmr-medium-commercial.onnx`（129,345,069 B，输入 `image [1,3,288,288]` + `cliff_cond [1,3]`，输出 `mhr_params [1,204]`、`shape_params [1,45]`、`cam_trans [1,3]`、`joints_2d [1,70,2]`）和 `mhr-body.onnx`（12,676,712 B，由 mhr_params/shape_params 输出 `joints_3d [1,70,3]` 与 18,439 顶点）。官方代码为 Apache-2.0，权重为 SAM License（非 CC BY-NC，可商用；Paper/README 标称 PA-MPJPE 72.2 mm，低于默认权重 48.8 mm）。
- CPU FP32（Adowa 16 帧）：新网络 36.52 ms + mhr-body 8.91 ms ≈ **45.4 ms/帧**（旧默认 InstantHMR 50.76 ms）；相对骨架平均误差 **0.1274 m**（单帧 0.0425–0.1984 m，单关节最大 0.467 m），`cam_trans` 平均差 1.044 m（绝对尺度约定不同）。
- Quark 默认 XINT8（48 帧标定，210.3 s，33,398,890 B）：`joints_3d` 相对骨架平均误差 **0.5746 m**（0.488–0.691 m），`cam_trans` 差 2.809 m，`joints_2d` 0.28 px，`mhr_params` 最大 4.606、`shape_params` 最大 3.585；CPU 延迟 FP32 34.5 ms → XINT8 54.1 ms（更慢）。精度不可用，因此未继续做 NPU 编译。
- 结论：可作为**商用场景的 CPU FP32 备选**（尚未接入 `xdna1_mocap`；接入需支持 288 输入、mhr-body 两步推理和不同尺度约定），但同样无法解决 NPU 3D 问题。

### 8.2 RTMW3D-X（133 点 whole-body 3D）

- 来源：Hugging Face `Soykaf/RTMW3D-x`：`rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx`（369,330,857 B，550 nodes，140 Conv / 9 MatMul）。输入 `input [1,3,384,288]`；输出 SimCC logits `output [1,133,576]`（x）、`1554 [1,133,768]`（y）、`1556 [1,133,576]`（z）。按 rtmlib-ts 语义：bbox padding 1.25、保持宽高比 letterbox 到 288×384、ImageNet RGB 归一化；`x=argmax/576*scaleW-scaleW/2+cx`，`y=argmax/768*scaleH-scaleH/2+cy`，`z=argmax/576*2.1744869-2.1744869/2`（root-relative 米，无相机平移）。
- CPU FP32（Adowa 16 帧）：单帧 warm **约 123 ms**（121–138 ms）；z 范围约 ±0.2 m，按儿童身高 1.15 m 估算脊柱中位长 0.43 m，肩/髋 3D 线在正/背面帧方向翻转合理；但无整体 camera translation，x/y 为像素，要落到米制 play-space 需自行用框高/人物身高估 mpp 和相机深度，速度也明显慢于 InstantHMR 整链路。
- FP32 直送 VitisAI EP：加载 28.7 s，缓存仅 `4x4_genuine.xclbin` + `context.json`（无 xmodel）；首跑 129.2 ms、warm 121.6 ms、CPU 122.4 ms，三输出 maxdiff=0 → 实际 **CPU fallback**。
- Quark 默认 XINT8（48 帧标定，481.7 s，93,378,186 B）：CPU 213.0±9.3 ms；16 帧对比 FP32：body17 2D MAE **x 81.7 / y 116.6 crop px**、z 0.1026 m（全 133 点 z p95 0.325 m），score 均值 0.683 → 0.115；输出 logits 相关系数 x 0.222 / y 0.191 / z 0.764，argmax 大量跳变，精度不可用。追加变体均无效：MinMax 标定 body17 x 94.6 / y 76.7、per-channel 98.5 / 105.2、仅量化 Conv 77.8 / 91.1、排除全部 MatMul 96.2 / 103.3（单位 crop px；全 133 点误差更大，详见 `docs/EXPERIMENT_REPORT.md` 表 4-13 与 `docs/data/rtmw3d_quant_summary.json`）。
- XINT8 → VitisAI NPU：Quark 生成图中 3 个 `Clip` 节点缺省 max 输入（`/mlp/...`、`/mlp2/...`、`/gau/ln/...`），XIR 报 `not support clip min&max default value` 并取消转换；手工给三者补显式 `max=1e30` 后编译成功（加载 164.8 s），生成 **152,649,513 B xmodel**、9 个 IPU 子图；但首次运行在 `subgraph_(/Concat_1_output_0_vaip_1659)` **DPU timeout 30 s（ERT_CMD_STATE_ERR）**，随机输入重试复现，未得到可用 NPU 推理。
- 结论：RTMW3D-X 在本机 XDNA1（4×4）上量化精度与 DPU 运行均未通过，CPU FP32 也慢于 InstantHMR；暂不接入 `xdna1_mocap`。

## 9. 本轮 3D 路线结论

- 结论：当前可用主线保持：**NPU 跑 YOLOv8n-pose（2D，约 18 ms）+ CPU FP32 InstantHMR（3D，约 48 ms）+ CPU FP32 面捕（约 6 ms）**，Adowa 929 帧 13.85 fps。
- XDNA1 上的 3D NPU 需要另找对 INT8 不敏感的小模型，或拆分网络保留 SimCC/attention 高精度并避免超大 DPU 子图；当前评估的两个备选（InstantHMR medium-commercial、RTMW3D-X）均未达切换标准。
- **完整论文素材报告**见 [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md)（含 5 张图表、全部对比表、复现命令与有效性威胁讨论）。