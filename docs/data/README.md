# 汇总数据说明

本目录保存 `docs/EXPERIMENT_REPORT.md` 中表格与图表的机器可读来源文件。原始视频与模型权重不随仓库分发。

| 文件 | 生成来源 | 说明 | 许可/归属 |
|---|---|---|---|
| `adowa_3d_v3.json` | `xdna1_mocap` CLI，Adowa 929 帧，NPU 2D + CPU InstantHMR | 最终摘要：吞吐、timing、tracker 覆盖率、位置/旋转范围 | 数值由 CC BY-SA 4.0 视频 `Adowa Dance 01.webm`（作者 Quami43，Wikimedia Commons）派生 |
| `adowa_3d_trace.json` | 同上（逐帧） | 每帧 `box`、`score`、`hip/chest/lfoot/rfoot` 位置与欧拉角，共 929 条 | 同上，衍生数据按 CC BY-SA 4.0 共享，署名 Quami43 |
| `kettlebell_cal_summary.json` | `xdna1_mocap` CLI，Kettlebell 526 帧，`--body-calib 60 --smooth 1` | 最终摘要：标定几何、模式计数、位置范围 | 数值由 CC BY-SA 4.0 视频 `Double Overhead Kettlebell Waiters Squat.webm`（作者 Cavemantraining）派生 |
| `instanthmr_summary.json` | `summarize_instanthmr.py`（2026-12-17 统一协议重测） | InstantHMR 默认 / medium-commercial 的 16 帧精度对比与 3×20 次延迟测试 | 本工作数据；模型权重许可见报告表 3-2 |
| `rtmw3d_quant_summary.json` | `summarize_rtmw3d.py`（2026-12-17） | RTMW3D-X FP32 与 5 个 XINT8 变体的 16 帧精度、logits 相关与延迟 | 本工作数据；RTMW3D 上游权重许可待专项审计 |

注意：`instanthmr_summary.json` 与 `rtmw3d_quant_summary.json` 中的误差是**相对同帧 FP32 参考的一致性误差**，不是对真实 3D 动捕的 PA-MPJPE/MPJPE。