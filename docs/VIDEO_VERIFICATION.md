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