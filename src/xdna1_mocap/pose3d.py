"""Monocular 3D pose backend (InstantHMR MHR70) + 3D VRChat tracker solver.

Official InstantHMR ONNX contract (rtmlib-ts / InstantHMR):
  input  image      float32 [1, 3, 224, 224]  ImageNet-normalized square crop
  input  cliff_cond float32 [1, 3]            bbox centre (normalized -1..1) + size ratio
  output mhr_params/batch shape/cam_trans/joints_2d/joints_3d
``joints_3d + cam_trans`` is in metres in the camera frame: +X image right,
+Y down, +Z away from the camera. ``Pose3DSolver`` converts to a Unity-style
tracking space with +Y up and +Z toward the camera: (x, y, z) -> (-x, -y, -z),
which is a 180-degree rotation about Y, so a subject facing the camera gets
identity orientation (yaw 0) for hip, chest, feet and head.

This module deliberately does NOT depend on fixed camera calibration: scale and
depth come from the 3D model every frame, rotations come from 3D joint vectors,
and the optional foot lock only suppresses stance-foot sliding.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vrc_osc import TrackerPose

from .trackers import TrackerSolution

__all__ = [
    "HmrResult",
    "InstantHMR",
    "Pose3DSolverConfig",
    "Pose3DSolver",
    "MHR70_NAMES",
    "MHR",
    "preprocess_instanthmr",
]

INPUT_SIZE = 224
CROP_EXPAND = 1.2
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MHR70_NAMES: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_big_toe_tip", "left_small_toe_tip", "left_heel",
    "right_big_toe_tip", "right_small_toe_tip", "right_heel",
    "right_thumb_tip", "right_thumb_first_joint", "right_thumb_second_joint",
    "right_thumb_third_joint", "right_index_tip", "right_index_first_joint",
    "right_index_second_joint", "right_index_third_joint", "right_middle_tip",
    "right_middle_first_joint", "right_middle_second_joint",
    "right_middle_third_joint", "right_ring_tip", "right_ring_first_joint",
    "right_ring_second_joint", "right_ring_third_joint", "right_pinky_tip",
    "right_pinky_first_joint", "right_pinky_second_joint",
    "right_pinky_third_joint", "right_wrist",
    "left_thumb_tip", "left_thumb_first_joint", "left_thumb_second_joint",
    "left_thumb_third_joint", "left_index_tip", "left_index_first_joint",
    "left_index_second_joint", "left_index_third_joint", "left_middle_tip",
    "left_middle_first_joint", "left_middle_second_joint",
    "left_middle_third_joint", "left_ring_tip", "left_ring_first_joint",
    "left_ring_second_joint", "left_ring_third_joint", "left_pinky_tip",
    "left_pinky_first_joint", "left_pinky_second_joint",
    "left_pinky_third_joint", "left_wrist",
    "left_olecranon", "right_olecranon", "left_cubital_fossa",
    "right_cubital_fossa", "left_acromion", "right_acromion", "neck",
)
MHR = {name: i for i, name in enumerate(MHR70_NAMES)}


@dataclass
class HmrResult:
    """Raw InstantHMR outputs; ``joints_cam`` is (70,3) camera-frame metres (Y down)."""

    joints_cam: np.ndarray
    cam_translation: np.ndarray
    joints_2d_norm: np.ndarray | None = None
    mhr_params: np.ndarray | None = None
    shape_params: np.ndarray | None = None
    inference_ms: float = 0.0


def preprocess_instanthmr(
    frame_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float] | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Square 1.2x crop -> ImageNet-normalized NCHW + CLIFF conditioning."""
    if frame_bgr is None or frame_bgr.ndim != 3:
        raise ValueError("frame_bgr must be HxWx3")
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    w, h = x2 - x1, y2 - y1
    if not np.isfinite([w, h]).all() or w < 2.0 or h < 2.0:
        raise ValueError(f"invalid bbox: {bbox_xyxy!r}")
    ih, iw = frame_bgr.shape[:2]
    cx, cy = x1 + w * 0.5, y1 + h * 0.5
    size = max(w, h) * CROP_EXPAND
    x0, y0 = cx - size * 0.5, cy - size * 0.5
    scale = INPUT_SIZE / size
    m = np.array([[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]], dtype=np.float32)
    crop = cv2.warpAffine(
        frame_bgr, m, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    image = ((rgb - _MEAN) / _STD).transpose(2, 0, 1)[None]
    cliff = np.array(
        [[2.0 * (cx / iw) - 1.0, 2.0 * (cy / ih) - 1.0, max(w, h) / max(iw, ih)]],
        dtype=np.float32,
    )
    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(cliff, dtype=np.float32)


class InstantHMR:
    """ONNX Runtime wrapper for the InstantHMR ONNX model (CPU or VitisAI NPU)."""

    def __init__(
        self,
        model_path: str | Path,
        provider: str = "cpu",
        xclbin: str | Path | None = None,
        cache_dir: str | Path | None = None,
        cache_key: str = "xdna1_instanthmr_v1",
    ):
        import onnxruntime as ort

        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"InstantHMR ONNX not found: {model_path}")
        provider = provider.lower()
        if provider == "npu":
            if xclbin is None:
                raise ValueError("xclbin is required for provider='npu'")
            cache = Path(cache_dir) if cache_dir else Path.cwd() / ".instanthmr_cache"
            cache.mkdir(parents=True, exist_ok=True)
            opts = {
                "target": "X1",
                "xlnx_enable_py3_round": 0,
                "xclbin": str(Path(xclbin).resolve()),
                "log_level": "error",
                "cache_dir": str(cache.resolve()),
                "cache_key": cache_key,
                "enable_cache_file_io_in_mem": "0",
            }
            self.session = ort.InferenceSession(
                str(model_path), providers=["VitisAIExecutionProvider"], provider_options=[opts]
            )
        elif provider == "cpu":
            self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        else:
            raise ValueError("provider must be 'cpu' or 'npu'")
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]

    def infer(self, frame_bgr: np.ndarray, bbox_xyxy: Any) -> HmrResult:
        image, cliff = preprocess_instanthmr(frame_bgr, bbox_xyxy)
        feeds = {"image": image, "cliff_cond": cliff}
        t0 = time.perf_counter()
        out = self.session.run(self.output_names, feeds)
        dt = (time.perf_counter() - t0) * 1000.0
        # Output order is the model contract; fall back by name if re-exported.
        by_name = dict(zip(self.output_names, out))
        mhr = by_name.get("mhr_params", out[0])
        shape = by_name.get("shape_params", out[1]) if len(out) > 1 else None
        cam = by_name.get("cam_trans", out[2]) if len(out) > 2 else None
        j2d = by_name.get("joints_2d", out[3]) if len(out) > 3 else None
        j3d = by_name.get("joints_3d", out[4]) if len(out) > 4 else None
        if j3d is None or cam is None:
            raise RuntimeError("InstantHMR model did not return joints_3d/cam_trans")
        joints_cam = np.asarray(j3d, dtype=np.float32)[0] + np.asarray(cam, dtype=np.float32)[0]
        return HmrResult(
            joints_cam=joints_cam.astype(np.float32),
            cam_translation=np.asarray(cam, dtype=np.float32)[0].copy(),
            joints_2d_norm=None if j2d is None else np.asarray(j2d, dtype=np.float32)[0].copy(),
            mhr_params=np.asarray(mhr, dtype=np.float32)[0].copy(),
            shape_params=None if shape is None else np.asarray(shape, dtype=np.float32)[0].copy(),
            inference_ms=float(dt),
        )


# ----------------------------- quaternion helpers -----------------------------
def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v * 0.0


def _mat_to_quat(m: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> (w, x, y, z) unit quaternion."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = float(np.sqrt(tr + 1.0) * 2.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = float(np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0)
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = float(np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0)
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = float(np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0)
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = _normalize(q0.astype(np.float64))
    q1 = _normalize(q1.astype(np.float64))
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return _normalize(q0 + t * (q1 - q0))
    theta = float(np.arccos(dot))
    s = float(np.sin(theta))
    return _normalize((np.sin((1.0 - t) * theta) / s) * q0 + (np.sin(t * theta) / s) * q1)


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    dot = abs(float(np.dot(_normalize(q0.astype(np.float64)), _normalize(q1.astype(np.float64)))))
    return 2.0 * float(np.arccos(float(np.clip(dot, -1.0, 1.0))))


def _euler_deg_from_quat(q: np.ndarray) -> tuple[float, float, float]:
    """Unity-style Euler (x, y, z) degrees from R = Ry(y) * Rx(x) * Rz(z)."""
    m = _quat_to_mat(q)
    sx = float(np.clip(-m[1, 2], -1.0, 1.0))
    x = float(np.arcsin(sx))
    cx = float(np.cos(x))
    if abs(cx) > 1e-5:
        y = float(np.arctan2(m[0, 2], m[2, 2]))
        z = float(np.arctan2(m[1, 0], m[1, 1]))
    else:
        y = float(np.arctan2(-m[2, 0], m[0, 0]))
        z = 0.0
    return tuple(float(np.degrees(v)) for v in (x, y, z))  # type: ignore[return-value]


def _basis_quat(right: np.ndarray, up: np.ndarray) -> np.ndarray | None:
    """Build local X=right, Y=up, Z=right x up; returns quaternion or None."""
    u = _normalize(up.astype(np.float64))
    if float(np.linalg.norm(u)) < 0.5:
        return None
    r = right.astype(np.float64) - u * float(np.dot(right, u))
    if float(np.linalg.norm(r)) < 1e-5:
        return None
    r = _normalize(r)
    f = _normalize(np.cross(r, u))
    if float(np.linalg.norm(f)) < 0.5:
        return None
    m = np.column_stack([r, u, f])
    return _mat_to_quat(m)


@dataclass
class Pose3DSolverConfig:
    smooth_alpha: float = 0.5            # 1.0 = no orientation smoothing
    max_turn_deg_per_frame: float = 35.0
    min_hip_width_m: float = 0.08
    min_shoulder_width_m: float = 0.12
    min_head_width_m: float = 0.035
    min_foot_length_m: float = 0.03
    foot_lock: bool = True
    foot_lock_step_m: float = 0.04       # max horizontal raw move per frame to start lock
    foot_lift_margin_m: float = 0.05     # stance if within this of the lower foot
    foot_release_margin_m: float = 0.10  # unlock once this far above the lower foot
    foot_lock_break_m: float = 0.22      # unlock if raw foot strays this far from lock
    # Root stabilisation + local play-space anchoring (needed for VRChat OSC).
    anchor_origin: bool = True           # put initial hips over (0, floor, 0)
    origin_calib_frames: int = 12        # frames used for median origin/floor estimate
    root_smooth_alpha: float = 0.4       # EMA on HMR camera-space root translation
    root_max_step_m: float = 0.25        # clamp filtered-root correction per frame
    root_outlier_dist_m: float = 1.0     # reject raw root jumps larger than this
    root_resync_frames: int = 10         # consecutive outliers before re-acquiring


class Pose3DSolver:
    """Stateful InstantHMR MHR70 -> VRChat 8 trackers with rotations and foot lock."""

    def __init__(self, config: Pose3DSolverConfig | None = None):
        self.config = config or Pose3DSolverConfig()
        self._prev_quat: dict[str, np.ndarray] = {}
        self._prev_raw_foot: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._locked_foot: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self._last_hip_quat: np.ndarray | None = None
        self._last_chest_quat: np.ndarray | None = None
        self._root_filtered: np.ndarray | None = None
        self._root_outliers: int = 0
        self._origin: np.ndarray | None = None
        self._origin_samples: list[np.ndarray] = []
        self._origin_frozen: bool = False

    def _filter_root(self, root_t: np.ndarray) -> np.ndarray:
        """Reject implausible HMR camera-translation jumps and smooth the rest."""
        cfg = self.config
        if self._root_filtered is None:
            self._root_filtered = root_t.copy()
            self._root_outliers = 0
            return self._root_filtered
        delta = root_t - self._root_filtered
        delta[1] = 0.0  # vertical placement comes from the local skeleton + floor
        dist = float(np.linalg.norm(delta))
        if dist > cfg.root_outlier_dist_m:
            self._root_outliers += 1
            if cfg.root_resync_frames > 0 and self._root_outliers >= cfg.root_resync_frames:
                self._root_filtered = root_t.copy()
                self._root_outliers = 0
            return self._root_filtered
        self._root_outliers = 0
        if cfg.root_max_step_m > 0 and dist > cfg.root_max_step_m:
            delta = delta * (cfg.root_max_step_m / dist)
        alpha = float(np.clip(cfg.root_smooth_alpha, 0.0, 1.0))
        self._root_filtered = self._root_filtered + alpha * delta
        return self._root_filtered

    def _anchor(self, root_t: np.ndarray) -> np.ndarray:
        """Return horizontal play-space origin (x, 0, z); y=0 is the floor."""
        cfg = self.config
        if not cfg.anchor_origin:
            return np.zeros(3, dtype=np.float64)
        if self._origin is None:
            self._origin = np.array([root_t[0], 0.0, root_t[2]], dtype=np.float64)
            self._origin_samples = [self._origin.copy()]
            self._origin_frozen = cfg.origin_calib_frames <= 1
        elif not self._origin_frozen:
            self._origin_samples.append(np.array([root_t[0], 0.0, root_t[2]], dtype=np.float64))
            new_origin = np.median(np.asarray(self._origin_samples), axis=0)
            if not np.allclose(new_origin, self._origin, atol=1e-6):
                # Moving origin invalidates locked feet; release them once.
                self._locked_foot = {"left": None, "right": None}
                self._prev_raw_foot = {"left": None, "right": None}
            self._origin = new_origin
            if len(self._origin_samples) >= max(1, cfg.origin_calib_frames):
                self._origin_frozen = True
        return self._origin

    def _smooth_quat(self, key: str, q_new: np.ndarray | None) -> np.ndarray:
        prev = self._prev_quat.get(key)
        if q_new is None:
            return prev if prev is not None else np.array([1.0, 0.0, 0.0, 0.0])
        q_new = _normalize(q_new.astype(np.float64))
        if prev is None:
            out = q_new
        else:
            prev = _normalize(prev)
            dot = float(np.dot(prev, q_new))
            q_aligned = q_new if dot >= 0 else -q_new
            angle = _quat_angle(prev, q_aligned)
            max_rad = np.radians(self.config.max_turn_deg_per_frame)
            target = q_aligned
            if angle > max_rad > 0:
                target = _slerp(prev, q_aligned, max_rad / angle)
            alpha = float(np.clip(self.config.smooth_alpha, 0.0, 1.0))
            out = target if alpha >= 0.999 else _slerp(prev, target, alpha)
        self._prev_quat[key] = out
        return out

    def _quat_for_segment(
        self, key: str, right: np.ndarray, up: np.ndarray, min_width: float, fallback: np.ndarray | None
    ) -> np.ndarray:
        r = right.copy()
        # Gate on the horizontal component so collapsed/foreshortened lines don't drive yaw.
        r_horiz = float(np.hypot(r[0], r[2]))
        q = None
        if r_horiz >= min_width:
            q = _basis_quat(right, up)
        if q is None:
            q = fallback if fallback is not None else self._prev_quat.get(key)
        return self._smooth_quat(key, q)

    def _foot_quat(self, key: str, toe_mid: np.ndarray, heel: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        fwd = toe_mid - heel
        fwd_h = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float64)
        if float(np.linalg.norm(fwd_h)) < self.config.min_foot_length_m:
            return self._smooth_quat(key, fallback)
        f = _normalize(fwd_h)
        u = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        r = _normalize(np.cross(u, f))
        q = _mat_to_quat(np.column_stack([r, u, f]))
        return self._smooth_quat(key, q)

    def _foot_lock(self, side: str, raw: np.ndarray, min_y: float) -> np.ndarray:
        cfg = self.config
        prev = self._prev_raw_foot[side]
        locked = self._locked_foot[side]
        step_h = 0.0 if prev is None else float(np.hypot(raw[0] - prev[0], raw[2] - prev[2]))
        out = raw
        if locked is not None:
            dist = float(np.hypot(raw[0] - locked[0], raw[2] - locked[2]))
            if raw[1] > min_y + cfg.foot_release_margin_m or dist > cfg.foot_lock_break_m:
                self._locked_foot[side] = None
            else:
                out = locked
        elif raw[1] <= min_y + cfg.foot_lift_margin_m and step_h <= cfg.foot_lock_step_m:
            self._locked_foot[side] = raw.copy()
            out = self._locked_foot[side]
        self._prev_raw_foot[side] = raw.copy()
        return out

    def solve(self, joints_cam: np.ndarray, *, foot_lock: bool | None = None) -> TrackerSolution:
        """Convert camera-frame InstantHMR joints (70,3, Y down) to 8 trackers + head."""
        pts = np.asarray(joints_cam, dtype=np.float64)
        if pts.shape != (70, 3):
            raise ValueError(f"expected joints_cam (70,3), got {pts.shape}")
        if not np.isfinite(pts).all():
            raise ValueError("joints_cam contains NaN/Inf")
        cfg = self.config
        # Camera (X right, Y down, Z away) -> tracking (X right, Y up, Z toward camera):
        # p_T = -p_cam. Decompose into root translation + hip-relative skeleton so
        # HMR translation jitter does not stretch/compress the limbs.
        hips_cam = 0.5 * (pts[MHR["left_hip"]] + pts[MHR["right_hip"]])
        root_raw = -hips_cam
        root_filtered = self._filter_root(root_raw)
        root_t = root_filtered.copy()
        if not cfg.anchor_origin:
            root_t[1] = root_raw[1]
        rel = -(pts - hips_cam)  # tracking-space vectors relative to the hip centre

        def jr(name: str) -> np.ndarray:
            return rel[MHR[name]]

        l_hip_r, r_hip_r = jr("left_hip"), jr("right_hip")
        l_sho_r, r_sho_r = jr("left_shoulder"), jr("right_shoulder")
        chest_rel = 0.5 * (l_sho_r + r_sho_r)
        torso_up = chest_rel - 0.5 * (l_hip_r + r_hip_r)
        if float(np.linalg.norm(torso_up)) < 0.05:
            torso_up = np.array([0.0, 1.0, 0.0])

        # ---- global root + play-space origin (floor anchor) ----
        # Vertical placement is taken from the local skeleton (lowest ankle = floor)
        # so camera pitch/handheld HMR translation noise cannot make the avatar float.
        floor_rel_y = float(min(rel[MHR["left_ankle"], 1], rel[MHR["right_ankle"], 1]))
        origin = self._anchor(root_t)

        def world_vec(v: np.ndarray) -> np.ndarray:
            out = root_t + v - origin
            if cfg.anchor_origin:
                out = out.copy()
                out[1] = float(v[1] - floor_rel_y)
            return out

        def jp(name: str) -> np.ndarray:
            return world_vec(rel[MHR[name]])

        # ---- orientations (translation invariant: use hip-relative vectors) ----
        hip_width = float(np.hypot(*(r_hip_r - l_hip_r)[[0, 2]]))
        hip_q_new = _basis_quat(r_hip_r - l_hip_r, torso_up) if hip_width >= cfg.min_hip_width_m else None
        hip_q = self._smooth_quat("hip", hip_q_new if hip_q_new is not None else self._last_hip_quat)
        self._last_hip_quat = hip_q

        chest_q = self._quat_for_segment("chest", r_sho_r - l_sho_r, torso_up, cfg.min_shoulder_width_m, hip_q)
        self._last_chest_quat = chest_q

        # Head: ear line (primary) + eye line fallback; up from neck to ear/eye level.
        l_ear, r_ear = jr("left_ear"), jr("right_ear")
        l_eye, r_eye = jr("left_eye"), jr("right_eye")
        neck = jr("neck")
        ear_mid = 0.5 * (l_ear + r_ear)
        eye_mid = 0.5 * (l_eye + r_eye)
        head_pos = world_vec(eye_mid) + 0.03 * np.array([0.0, 1.0, 0.0])
        head_up = ear_mid - neck
        if float(np.linalg.norm(head_up)) < 0.03:
            head_up = np.array([0.0, 1.0, 0.0])
        ear_width = float(np.hypot(*(r_ear - l_ear)[[0, 2]]))
        eye_width = float(np.hypot(*(r_eye - l_eye)[[0, 2]]))
        head_right = r_ear - l_ear if ear_width >= cfg.min_head_width_m else r_eye - l_eye
        head_q_new = _basis_quat(head_right, head_up) if max(ear_width, eye_width) >= cfg.min_head_width_m else None
        head_q = self._smooth_quat("head", head_q_new if head_q_new is not None else self._prev_quat.get("head"))

        l_foot_q = self._foot_quat(
            "left_foot", 0.5 * (jr("left_big_toe_tip") + jr("left_small_toe_tip")), jr("left_heel"), hip_q
        )
        r_foot_q = self._foot_quat(
            "right_foot", 0.5 * (jr("right_big_toe_tip") + jr("right_small_toe_tip")), jr("right_heel"), hip_q
        )

        # ---- positions (filtered root + hip-relative skeleton + optional foot lock) ----
        l_ank, r_ank = jp("left_ankle"), jp("right_ankle")
        do_lock = cfg.foot_lock if foot_lock is None else foot_lock
        min_y = float(min(l_ank[1], r_ank[1]))
        if do_lock:
            l_foot_pos = self._foot_lock("left", l_ank, min_y)
            r_foot_pos = self._foot_lock("right", r_ank, min_y)
        else:
            l_foot_pos, r_foot_pos = l_ank, r_ank

        def euler(q: np.ndarray) -> tuple[float, float, float]:
            return _euler_deg_from_quat(q)

        hip_pos = world_vec(np.zeros(3, dtype=np.float64))
        chest_pos = world_vec(chest_rel)
        poses = {
            1: TrackerPose(tuple(float(v) for v in hip_pos), euler(hip_q)),  # type: ignore[arg-type]
            2: TrackerPose(tuple(float(v) for v in chest_pos), euler(chest_q)),  # type: ignore[arg-type]
            3: TrackerPose(tuple(float(v) for v in l_foot_pos), euler(l_foot_q)),  # type: ignore[arg-type]
            4: TrackerPose(tuple(float(v) for v in r_foot_pos), euler(r_foot_q)),  # type: ignore[arg-type]
            5: TrackerPose(tuple(float(v) for v in jp("left_knee")), euler(hip_q)),  # type: ignore[arg-type]
            6: TrackerPose(tuple(float(v) for v in jp("right_knee")), euler(hip_q)),  # type: ignore[arg-type]
            7: TrackerPose(tuple(float(v) for v in jp("left_elbow")), euler(chest_q)),  # type: ignore[arg-type]
            8: TrackerPose(tuple(float(v) for v in jp("right_elbow")), euler(chest_q)),  # type: ignore[arg-type]
        }
        head = TrackerPose(
            tuple(float(v) for v in head_pos),  # type: ignore[arg-type]
            euler(head_q),
        )
        return TrackerSolution(
            poses=poses,
            head=head,
            head_has_position=True,
            mode="full_body_3d",
            meters_per_pixel=None,
            reasons=[],
        )