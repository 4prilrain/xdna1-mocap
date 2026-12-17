import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
OUT = r'C:\Users\1\Doubao\chats\2026-12-16\new-chat-1\xdna1-mocap\docs\figures'
os.makedirs(OUT, exist_ok=True)
LIVE = r'D:\RyzenAI-Test\live'

# ---------- Fig 1 pipeline ----------
fig, ax = plt.subplots(figsize=(14.4, 6.8))
ax.set_xlim(0, 14.4); ax.set_ylim(0, 6.8); ax.axis('off')
C_IN = '#ECEFF4'; C_NPU = '#D8F3DC'; C_CPU = '#DCEBFA'; C_OUT = '#FDE2E4'; EDGE = '#4A5568'
def box(x, y, w, h, text, fc, fs=10.0, weight='normal'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.10', fc=fc, ec=EDGE, lw=1.2)
    ax.add_patch(p); ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fs, weight=weight, color='#1A202C', linespacing=1.35)
def arrow(x1, y1, x2, y2, color='#4A5568'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, lw=1.3, color=color, shrinkA=2, shrinkB=2))
# Title
ax.text(0.35, 6.45, '图 1  面向 VRChat 的 XDNA1 NPU 动捕/面捕系统总体架构', fontsize=13, weight='bold', color='#1A202C')
ax.text(0.35, 6.12, 'NPU 仅承担 2D CNN 姿态检测；3D 重建与面部网格在当前工具链下走 CPU，不占用 VRChat GPU。', fontsize=9.2, color='#4A5568')
# Input and branches
box(0.30, 2.85, 1.55, 1.25, '输入\n摄像头 / 公开视频\n(1280×720 或 1080p)', C_IN, 9.2)
box(2.35, 2.85, 1.95, 1.25, 'YOLOv8n-pose\n640×640 · XINT8\nXDNA1 NPU ≈11.6 ms', C_NPU, 9.3, 'bold')
arrow(1.85, 3.48, 2.35, 3.48)
# camera -> face branch (elbow arrow)
ax.plot([1.07, 1.07], [2.85, 1.45], color='#4A5568', lw=1.3)
arrow(1.07, 1.45, 2.35, 1.45)
box(2.35, 0.88, 1.95, 1.15, 'MediaPipe Face Mesh\n468 点 · CPU FP32/XINT8\n2.26 / 4.69 ms', C_CPU, 9.1)
# 2D branches
box(4.85, 4.55, 2.45, 1.20, '2.5D 固定机位求解器\nBodyCalibrator (p90 躯干)\nZ=0 · 无身体旋转（基线）', C_CPU, 9.2)
arrow(4.30, 3.82, 4.85, 5.00)
ax.text(4.36, 4.35, '2D 姿态', fontsize=8.2, color='#2D3748')
box(4.85, 2.55, 2.45, 1.50, '3D 主干：InstantHMR\nCPU FP32 · 224×224 · 70 点 MHR\nhip-relative + 根节点门控\n最低踝地面锚定 + foot lock', C_CPU, 9.2, 'bold')
arrow(4.30, 3.35, 4.85, 3.30)
# trackers
box(7.85, 4.55, 2.30, 1.20, '2.5D Tracker (基线)\n8 点位置 + 近似朝向\n固定机位对照', C_CPU, 9.2)
arrow(7.30, 5.15, 7.85, 5.15)
box(7.85, 2.55, 2.30, 1.50, 'Pose3DSolver / Tracker\n8×身体 tracker\n(position + rotation)\nhead position + rotation', C_CPU, 9.2)
arrow(7.30, 3.30, 7.85, 3.30)
# face mapping
box(4.85, 0.88, 2.45, 1.15, '表情映射\n468 点 → 16 个\nUnified Expressions 输入', C_CPU, 9.1)
arrow(4.30, 1.45, 4.85, 1.45)
# OSC + VRChat
box(10.85, 2.35, 1.55, 1.95, 'OSC 输出\n/tracking/trackers\n/avatar/parameters\n(160 包/90 帧)', C_OUT, 9.0)
arrow(10.15, 3.30, 10.85, 3.30)
arrow(10.15, 5.15, 11.25, 4.30)
arrow(7.30, 1.45, 11.20, 2.35)
box(12.95, 2.82, 1.20, 1.00, 'VRChat\n(使用 GPU)', '#FFF3BF', 9.5, 'bold')
arrow(12.40, 3.32, 12.95, 3.32)
# legend
ly = 0.32
ax.add_patch(FancyBboxPatch((0.35, ly), 0.22, 0.20, boxstyle='round,pad=0.02,rounding_size=0.04', fc=C_NPU, ec=EDGE)); ax.text(0.67, ly+0.10, 'XDNA1 NPU', va='center', fontsize=8.3)
ax.add_patch(FancyBboxPatch((1.85, ly), 0.22, 0.20, boxstyle='round,pad=0.02,rounding_size=0.04', fc=C_CPU, ec=EDGE)); ax.text(2.17, ly+0.10, 'CPU 核', va='center', fontsize=8.3)
ax.add_patch(FancyBboxPatch((3.05, ly), 0.22, 0.20, boxstyle='round,pad=0.02,rounding_size=0.04', fc=C_OUT, ec=EDGE)); ax.text(3.37, ly+0.10, 'OSC 桥', va='center', fontsize=8.3)
ax.add_patch(FancyBboxPatch((4.30, ly), 0.22, 0.20, boxstyle='round,pad=0.02,rounding_size=0.04', fc='#FFF3BF', ec=EDGE)); ax.text(4.62, ly+0.10, 'VRChat (GPU)', va='center', fontsize=8.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig1_pipeline.png'), dpi=170); plt.close()

# ---------- Fig 2 latency ----------
fig, ax = plt.subplots(figsize=(9.2, 5.0))
labels = ['FaceMesh CPU FP32', 'FaceMesh CPU XINT8', 'YOLOv8n-pose NPU', 'FaceMesh NPU (精度失效)',
          'InstantHMR-mc FP32 (net+body)', 'InstantHMR 默认 FP32', 'InstantHMR-mc XINT8 (net)',
          'InstantHMR 默认 XINT8', 'RTMW3D-X FP32', 'RTMW3D-X XINT8 (默认)']
vals = [2.26, 4.69, 11.60, 6.27, 50.2, 56.5, 63.1, 111.8, 128.1, 213.0]
cols = ['#4C78A8', '#4C78A8', '#2E9B5B', '#9AA5B1', '#4C78A8', '#4C78A8', '#E0A33A', '#E0A33A', '#4C78A8', '#E0A33A']
y = np.arange(len(labels))[::-1]
ax.barh(y, vals, color=cols, height=0.62)
ax.set_xscale('log'); ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9.4)
ax.set_xlabel('单帧推理延迟 (ms，对数坐标；warm，纯模型/阶段推理)', fontsize=10)
ax.set_xlim(1, 500)
for yy, v in zip(y, vals):
    ax.text(v*1.12, yy, f'{v:.1f} ms', va='center', fontsize=9)
ax.grid(axis='x', ls='--', alpha=0.35)
ax.set_title('图 2  主要模型在 Ryzen 7 7840HS 上的单帧推理延迟对比', fontsize=12.5, weight='bold')
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig2_latency.png'), dpi=170); plt.close()

# ---------- Fig 3 quantization accuracy ----------
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={'width_ratios':[1,1.35]})
ax = axes[0]
names = ['默认权重 XINT8\n(相对骨架)', 'medium-commercial FP32\n(相对默认模型骨架)', 'medium-commercial XINT8\n(相对本模型 FP32 骨架)']
rel = [0.1289, 0.1274, 0.5746]
root = [0.903, 1.044, 2.809]
x = np.arange(len(names)); w = 0.36
ax.bar(x-w/2, rel, w, label='骨架相对 MAE (m)', color='#4C78A8')
ax.bar(x+w/2, root, w, label='根平移差 (m)', color='#F58518')
for i,(a,b) in enumerate(zip(rel,root)):
    ax.text(i-w/2, a+0.04, f'{a:.3f}', ha='center', fontsize=8.5)
    ax.text(i+w/2, b+0.04, f'{b:.3f}', ha='center', fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5); ax.set_ylabel('误差 (m)')
ax.set_title('(a) InstantHMR 系列量化误差（16 帧 Adowa）', fontsize=10.5, weight='bold')
ax.legend(fontsize=8); ax.grid(axis='y', ls='--', alpha=0.3); ax.set_ylim(0, 3.25)

ax = axes[1]
vn = ['FP32\n(基准)', '默认\nXINT8', 'MinMax\nXINT8', 'per-channel\nXINT8', '仅 Conv\nper-ch', '排除\nMatMul']
vx = [0, 81.66, 94.58, 98.45, 77.75, 96.22]
vy = [0, 116.61, 76.72, 105.22, 91.11, 103.32]
x = np.arange(len(vn)); w=0.36
ax.bar(x-w/2, vx, w, label='X 方向 (crop px)', color='#4C78A8')
ax.bar(x+w/2, vy, w, label='Y 方向 (crop px)', color='#54A24B')
for i,(a,b) in enumerate(zip(vx,vy)):
    if i>0:
        ax.text(i-w/2, a+2, f'{a:.0f}', ha='center', fontsize=8)
        ax.text(i+w/2, b+2, f'{b:.0f}', ha='center', fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(vn, fontsize=8.5); ax.set_ylabel('Body-17 2D MAE（288×384 裁剪像素）')
ax.set_title('(b) RTMW3D-X 量化变体 2D 误差（相对 FP32）', fontsize=10.5, weight='bold')
ax.legend(fontsize=8); ax.grid(axis='y', ls='--', alpha=0.3); ax.set_ylim(0, 135)
fig.suptitle('图 3  3D 模型量化精度对比', fontsize=12.5, weight='bold', y=1.01)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig3_quant_accuracy.png'), dpi=170, bbox_inches='tight'); plt.close()

# ---------- Fig 4 Adowa trace ----------
tr = json.load(open(os.path.join(LIVE, 'adowa_3d_trace.json')))
fr = np.arange(len(tr))
hip = np.array([r['hip'] for r in tr]); lf = np.array([r['lfoot'] for r in tr]); rf = np.array([r['rfoot'] for r in tr])
hr = np.array([r['hip_rot'] for r in tr]); cr = np.array([r['chest_rot'] for r in tr])
box = np.array([r['box'] for r in tr]); bh = box[:,3]-box[:,1]; y2h = box[:,3]/1080; cxw = (box[:,0]+box[:,2])/2/1920
fig, axes = plt.subplots(4, 1, figsize=(11.5, 9.0), sharex=True)
ax = axes[0]
for i,(c,lab) in enumerate([('x','x (m)'),('y','y (m)'),('z','z (m)')]):
    ax.plot(fr, hip[:,i], lw=1.1, label=lab, color=['#4C78A8','#54A24B','#F58518'][i])
ax.set_ylabel('hip 位置'); ax.legend(ncol=3, fontsize=8, loc='upper left'); ax.grid(alpha=0.25)
ax.set_title('图 4  Adowa 929 帧 3D 流水线逐帧输出（NPU 2D + CPU InstantHMR）', fontsize=12.5, weight='bold')
ax = axes[1]
ax.plot(fr, hr[:,1], lw=1.0, label='hip yaw', color='#4C78A8')
ax.plot(fr, cr[:,1], lw=0.9, label='chest yaw', color='#F58518', alpha=0.8)
ax.set_ylabel('yaw (°)'); ax.set_ylim(-190,190); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.25)
ax = axes[2]
ax.plot(fr, y2h, lw=1.0, label='box y2 / H', color='#7B3294')
ax.plot(fr, bh/1080, lw=0.9, label='box height / H', color='#008837', alpha=0.8)
ax.axhline(0.666, ls='--', lw=0.9, color='r'); ax.text(5, 0.675, 'y2 ≥ 0.666H', color='r', fontsize=8)
ax.set_ylabel('归一化框'); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.25)
ax = axes[3]
ax.plot(fr, lf[:,1], lw=1.0, label='left foot y', color='#4C78A8')
ax.plot(fr, rf[:,1], lw=1.0, label='right foot y', color='#54A24B', alpha=0.85)
ax.set_ylabel('foot y (m)'); ax.set_xlabel('帧号 (25 fps，共 929 帧)'); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig4_adowa_trace.png'), dpi=160); plt.close()

# ---------- Fig 5 kettlebell calibration ----------
kf = json.load(open(os.path.join(LIVE, 'kettlebell_frames.json')))
kfr = np.arange(len(kf)); bh = np.array([r['bh'] for r in kf]); hp = np.array([r['hip_py'] for r in kf]); ank = np.array([r['ankle_max_py'] for r in kf])
y2 = np.array([r['y2'] for r in kf]); gap = y2 - ank
fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True)
ax = axes[0]
ax.plot(kfr, bh, lw=1.1, color='#4C78A8', label='检测框高度 (px)')
ax.axhline(bh.mean(), ls='--', lw=0.9, color='gray'); ax.text(5, bh.mean()+18, f'均值 {bh.mean():.1f} px, CV {bh.std()/bh.mean():.3f}', fontsize=8.5, color='#333')
ax.set_ylabel('bbox 高度 (px)'); ax.set_ylim(220, 700); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.25)
ax.set_title('图 5  Kettlebell 526 帧检测框尺度变化与框底-脚踝偏差', fontsize=12, weight='bold')
ax = axes[1]
ax.plot(kfr, gap, lw=1.0, color='#F58518', label='框底 y2 − 最高 ankle 像素 y (px)')
ax.axhline(0, ls=':', color='gray')
ax.set_ylabel('偏差 (px)'); ax.set_xlabel('帧号 (25 fps，共 526 帧)'); ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(os.path.join(OUT, 'fig5_kettlebell_scale.png'), dpi=160); plt.close()
print('figures written to', OUT)
