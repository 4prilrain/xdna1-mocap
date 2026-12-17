# 图表说明

- `fig1_pipeline.png`：系统总体架构（文字/框图，自绘）。
- `fig2_latency.png`：主要模型单帧推理延迟对比（分别来自本机实测；数值见 `docs/EXPERIMENT_REPORT.md` 表 4-1 至 4-13）。
- `fig3_quant_accuracy.png`：InstantHMR 与 RTMW3D-X 量化误差（来自 `docs/data/instanthmr_summary.json` 与 `rtmw3d_quant_summary.json`）。
- `fig4_adowa_trace.png`：Adowa 929 帧逐帧 hip 位置、yaw、主角框与脚高（来自 `docs/data/adowa_3d_trace.json`；原视频 CC BY-SA 4.0，作者 Quami43）。
- `fig5_kettlebell_scale.png`：Kettlebell 526 帧检测框高度与框底-踝偏差（统计自检测结果；原视频 CC BY-SA 4.0，作者 Cavemantraining）。

复现绘图（需要 Python + numpy + matplotlib，字体 `Microsoft YaHei`；数据路径按本机 `D:\RyzenAI-Test\live` 配置）：

```powershell
python docs/figures/generate_figures.py
```

英文版论文投稿时可把脚本中的中文标签替换为英文；图中的数据与正文表格一致。