"""Monocular 2.5D body-tracker solver for VRChat OSC trackers.

This is a deliberately simple, explainable baseline:

* Full-body mode requires shoulders, hips, knees and ankles visible and the
  person box not touching the frame border. Positions are metres with +Y up and
  X=0 at the horizontal center of the frame (so lateral motion is preserved).
  Pass a ``BodyGeometry`` from ``BodyCalibrator`` (90th-percentile torso scale
  over a fixed window, frozen ground line and origin) for stable heights; the
  fallback scale is ``user_height_m`` / box height, which is sensitive to arms
  and squatting. Z is 0 for every tracker: single-camera depth is not solved
  yet, so the avatar moves correctly left/right/up/down (and squats/arm raises
  in the picture plane) but does not see forward/backward steps.
* If the body is not fully visible (e.g. head-and-shoulders webcam framing),
  no body trackers are sent. Only optional head yaw alignment is produced.
* Tracker rotations for body parts stay at (0, 0, 0); only head rotation
  (yaw) is estimated. VRChat uses head rotation for tracking-space yaw
  alignment and ignores head pitch/roll.

The output is a valid first closed-loop signal, not production FBT. A real
3D pose lifter or multi-camera setup is required for depth-accurate motion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import median
from typing import Any

import numpy as np

from vrc_osc.trackers import TRACKER_ROLES, TrackerPose

__all__ = [
    "TrackerCalibration",
    "TrackerSolution",
    "BodyGeometry",
    "BodyCalibrator",
    "estimate_yaw_from_coco",
    "solve_trackers",
]

# COCO-17 indices
NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR = 0, 1, 2, 3, 4
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_HIP, RIGHT_HIP = 11, 12
LEFT_KNEE, RIGHT_KNEE = 13, 14
LEFT_ANKLE, RIGHT_ANKLE = 15, 16

_FULL_BODY_REQUIRED = (
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
)
_KEYPOINT_NAMES = {
    LEFT_SHOULDER: "left_shoulder", RIGHT_SHOULDER: "right_shoulder",
    LEFT_HIP: "left_hip", RIGHT_HIP: "right_hip",
    LEFT_KNEE: "left_knee", RIGHT_KNEE: "right_knee",
    LEFT_ANKLE: "left_ankle", RIGHT_ANKLE: "right_ankle",
}


@dataclass(frozen=True)
class TrackerCalibration:
    user_height_m: float = 1.75
    min_full_body_visibility: float = 0.45
    min_elbow_visibility: float = 0.35
    min_head_visibility: float = 0.25
    border_margin_px: float = 4.0
    head_height_offset_m: float = 0.08
    min_box_height_px: float = 80.0
    # Fixed horizontal origin for world-space tracker output (fraction of frame width).
    # Using the frame center instead of the hip prevents hip X from being pinned to 0.
    origin_x_fraction: float = 0.5
    # Anthropometric defaults for one-shot full-body calibration:
    torso_ratio: float = 0.2857          # shoulder-to-hip length / body height (~0.50 m at 1.75 m)
    foot_height_m: float = 0.05          # ankle joint height above the sole/ground
    @property
    def min_visibility(self) -> float:
        return self.min_full_body_visibility


@dataclass(frozen=True)
class BodyGeometry:
    """Fixed static-camera body geometry from a neutral upright full-body calibration."""

    meters_per_pixel: float
    ground_y_px: float
    origin_x_px: float
    torso_px: float
    samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "meters_per_pixel": round(self.meters_per_pixel, 6),
            "ground_y_px": round(self.ground_y_px, 2),
            "origin_x_px": round(self.origin_x_px, 2),
            "torso_px": round(self.torso_px, 2),
            "samples": self.samples,
        }


class BodyCalibrator:
    """Collect a full-body calibration window and freeze metres/pixel + ground line + origin.

    Per-frame bbox height is unstable for 3D-looking positions: bbox grows with arms
    overhead and shrinks when bending/squatting, which inflates/deflates the scale
    and made hip height jump by >2x in the kettlebell test video. This calibrator
    estimates a single scale from the 90th percentile of torso length (shoulder-mid
    to hip-mid) over ``target_frames`` full-body frames and freezes the ground line
    from median ankle positions. The 90th percentile rejects foreshortened bent-over
    frames without requiring a perfect neutral pose every frame. Intended for a
    fixed camera and a person who stays at roughly the same distance.
    """

    def __init__(self, target_frames: int = 20, calibration: TrackerCalibration | None = None):
        if target_frames < 1:
            raise ValueError("target_frames must be >= 1")
        self.target_frames = int(target_frames)
        self.calibration = calibration or TrackerCalibration()
        self._torsos: list[float] = []
        self._ankles: list[float] = []
        self._widths: list[float] = []
        self.geometry: BodyGeometry | None = None

    @property
    def progress(self) -> tuple[int, int]:
        return len(self._torsos), self.target_frames

    @property
    def ready(self) -> bool:
        return self.geometry is not None

    def add(self, detection: Any, frame_shape: tuple[int, ...]) -> BodyGeometry | None:
        """Feed one detection; returns the frozen geometry when calibration completes."""
        if self.geometry is not None:
            return self.geometry
        reasons, bbox = _full_body_gate(detection, frame_shape, self.calibration)
        if reasons or bbox is None:
            return None
        kpts = np.asarray(detection.keypoints, dtype=np.float32)
        shoulder_mid = 0.5 * (kpts[LEFT_SHOULDER, :2] + kpts[RIGHT_SHOULDER, :2])
        hip_mid = 0.5 * (kpts[LEFT_HIP, :2] + kpts[RIGHT_HIP, :2])
        torso_px = float(np.linalg.norm(shoulder_mid - hip_mid))
        self._torsos.append(torso_px)
        self._ankles.append(float(max(kpts[LEFT_ANKLE, 1], kpts[RIGHT_ANKLE, 1])))
        self._widths.append(float(frame_shape[1]))
        if len(self._torsos) < self.target_frames:
            return None
        ordered = sorted(self._torsos)
        p90_idx = int(round(0.9 * (len(ordered) - 1)))
        torso_ref = float(ordered[p90_idx])
        torso_m = self.calibration.user_height_m * self.calibration.torso_ratio
        mpp = torso_m / max(torso_ref, 1e-6)
        ground_y = float(median(self._ankles)) + self.calibration.foot_height_m / mpp
        width = float(median(self._widths))
        self.geometry = BodyGeometry(
            meters_per_pixel=mpp,
            ground_y_px=ground_y,
            origin_x_px=width * self.calibration.origin_x_fraction,
            torso_px=torso_ref,
            samples=len(self._torsos),
        )
        return self.geometry


@dataclass
class TrackerSolution:
    poses: dict[int, TrackerPose] = field(default_factory=dict)
    head: TrackerPose | None = None
    head_has_position: bool = False
    mode: str = "none"  # "full_body" | "head_only" | "none"
    meters_per_pixel: float | None = None
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "head_has_position": self.head_has_position,
            "trackers": {str(k): TRACKER_ROLES[k] for k in sorted(self.poses)},
            "meters_per_pixel": None if self.meters_per_pixel is None else round(self.meters_per_pixel, 6),
            "head_yaw_deg": None if self.head is None else round(float(self.head.rotation[1]), 2),
            "reasons": list(self.reasons),
        }


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def estimate_yaw_from_coco(keypoints: np.ndarray, mirror: bool = False) -> float | None:
    """Rough head yaw in degrees from COCO nose + eye keypoints.

    Returns None when the eyes/nose are not usable. Positive yaw = looking to
    the subject's right (image right in an un-mirrored webcam frame).
    """
    pts = np.asarray(keypoints, dtype=np.float32)
    if pts.shape[0] < 5:
        return None
    nose, le, re = pts[NOSE], pts[LEFT_EYE], pts[RIGHT_EYE]
    if min(float(le[2]), float(re[2]), float(nose[2])) < 0.3:
        return None
    eye_dist = float(np.linalg.norm(le[:2] - re[:2]))
    if eye_dist < 2.0:
        return None
    eye_mid_x = 0.5 * float(le[0] + re[0])
    dx = float(nose[0] - eye_mid_x)
    yaw = float(np.degrees(np.arctan2(dx, 0.42 * eye_dist)))
    if mirror:
        yaw = -yaw
    return float(_clamp(yaw, -65.0, 65.0))


def _head_rotation_only(yaw: float | None) -> TrackerPose | None:
    if yaw is None:
        return None
    return TrackerPose(position=(0.0, 0.0, 0.0), rotation=(0.0, float(yaw), 0.0))


def _full_body_gate(
    detection: Any, frame_shape: tuple[int, ...], cfg: TrackerCalibration
) -> tuple[list[str], list[float] | None]:
    """Return (reasons, bbox); full body is usable when reasons is empty and bbox exists."""
    try:
        kpts = np.asarray(detection.keypoints, dtype=np.float32)
    except AttributeError as exc:
        raise TypeError("detection must expose .keypoints (17,3) and .xyxy") from exc
    if kpts.shape != (17, 3):
        raise ValueError(f"expected keypoints (17,3), got {kpts.shape}")
    if frame_shape is None or len(frame_shape) < 2:
        raise ValueError("frame_shape (h, w[, c]) is required")
    height, width = int(frame_shape[0]), int(frame_shape[1])
    reasons: list[str] = []
    required_vis = kpts[list(_FULL_BODY_REQUIRED), 2]
    if float(required_vis.min()) < cfg.min_visibility:
        for idx in _FULL_BODY_REQUIRED:
            if float(kpts[idx, 2]) < cfg.min_visibility:
                reasons.append(f"low visibility: {_KEYPOINT_NAMES[idx]}={float(kpts[idx, 2]):.2f}")
    bbox: list[float] | None = None
    try:
        bbox = [float(v) for v in detection.xyxy]
    except AttributeError:
        reasons.append("detection has no xyxy box")
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        box_h = max(0.0, y2 - y1)
        m = cfg.border_margin_px
        if x1 <= m or y1 <= m or x2 >= width - m or y2 >= height - m:
            reasons.append("person box touches frame border")
        if box_h < cfg.min_box_height_px:
            reasons.append(f"person box too small ({box_h:.0f}px)")
        for idx in _FULL_BODY_REQUIRED:
            x, y = float(kpts[idx, 0]), float(kpts[idx, 1])
            if x < 0 or x >= width or y < 0 or y >= height:
                reasons.append("body keypoint outside frame")
                break
    return reasons, bbox


def solve_trackers(
    detection: Any,
    frame_shape: tuple[int, ...],
    calibration: TrackerCalibration | None = None,
    head_yaw_deg: float | None = None,
    *,
    mirror: bool = False,
    force_full_body: bool = False,
    fixed_geometry: BodyGeometry | None = None,
    meters_per_pixel: float | None = None,
    ground_y_px: float | None = None,
    origin_x_px: float | None = None,
) -> TrackerSolution:
    """Turn a COCO-17 person detection into VRChat OSC tracker poses.

    Coordinates use +Y up, +X right and the fixed horizontal origin at the frame
    center (``origin_x_fraction``) so lateral body motion stays visible. Pass a
    calibrated ``BodyGeometry`` (or explicit overrides) to freeze scale and ground
    line; otherwise scale falls back to bbox height and ground to bbox bottom.
    """
    cfg = calibration or TrackerCalibration()
    try:
        kpts = np.asarray(detection.keypoints, dtype=np.float32)
    except AttributeError as exc:
        raise TypeError("detection must expose .keypoints (17,3) and .xyxy") from exc
    if kpts.shape != (17, 3):
        raise ValueError(f"expected keypoints (17,3), got {kpts.shape}")
    if frame_shape is None or len(frame_shape) < 2:
        raise ValueError("frame_shape (h, w[, c]) is required")
    height, width = int(frame_shape[0]), int(frame_shape[1])

    if head_yaw_deg is None:
        head_yaw_deg = estimate_yaw_from_coco(kpts, mirror=mirror)

    # ---------- full-body gate ----------
    reasons, bbox = _full_body_gate(detection, frame_shape, cfg)
    can_full_body = bbox is not None and not reasons
    if not can_full_body and not force_full_body:
        return TrackerSolution(
            poses={},
            head=_head_rotation_only(head_yaw_deg),
            head_has_position=False,
            mode="head_only" if head_yaw_deg is not None else "none",
            meters_per_pixel=None,
            reasons=reasons,
        )
    if bbox is None:
        raise ValueError("cannot solve full-body trackers without a person bbox")

    # ---------- full body positions ----------
    if fixed_geometry is not None:
        if meters_per_pixel is None:
            meters_per_pixel = fixed_geometry.meters_per_pixel
        if ground_y_px is None:
            ground_y_px = fixed_geometry.ground_y_px
        if origin_x_px is None:
            origin_x_px = fixed_geometry.origin_x_px
    x1, y1, x2, y2 = bbox
    box_h = max(1.0, y2 - y1)
    mpp = float(meters_per_pixel) if meters_per_pixel is not None else float(cfg.user_height_m) / box_h
    origin_x = float(origin_x_px) if origin_x_px is not None else width * cfg.origin_x_fraction
    ground_y = float(ground_y_px) if ground_y_px is not None else float(y2)

    def to_vr(px: float, py: float, z: float = 0.0) -> tuple[float, float, float]:
        return (
            (float(px) - origin_x) * mpp,
            max(0.0, (ground_y - float(py)) * mpp),
            float(z),
        )

    def pair(idx_a: int, idx_b: int) -> tuple[float, float]:
        return (
            0.5 * float(kpts[idx_a, 0] + kpts[idx_b, 0]),
            0.5 * float(kpts[idx_a, 1] + kpts[idx_b, 1]),
        )

    poses: dict[int, TrackerPose] = {
        1: TrackerPose(to_vr(*pair(LEFT_HIP, RIGHT_HIP))),             # hip
        2: TrackerPose(to_vr(*pair(LEFT_SHOULDER, RIGHT_SHOULDER))),   # chest
        3: TrackerPose(to_vr(float(kpts[LEFT_ANKLE, 0]), float(kpts[LEFT_ANKLE, 1]))),    # left foot
        4: TrackerPose(to_vr(float(kpts[RIGHT_ANKLE, 0]), float(kpts[RIGHT_ANKLE, 1]))),  # right foot
        5: TrackerPose(to_vr(float(kpts[LEFT_KNEE, 0]), float(kpts[LEFT_KNEE, 1]))),      # left knee
        6: TrackerPose(to_vr(float(kpts[RIGHT_KNEE, 0]), float(kpts[RIGHT_KNEE, 1]))),    # right knee
    }
    if float(kpts[LEFT_ELBOW, 2]) >= cfg.min_elbow_visibility:
        poses[7] = TrackerPose(to_vr(float(kpts[LEFT_ELBOW, 0]), float(kpts[LEFT_ELBOW, 1])))
    if float(kpts[RIGHT_ELBOW, 2]) >= cfg.min_elbow_visibility:
        poses[8] = TrackerPose(to_vr(float(kpts[RIGHT_ELBOW, 0]), float(kpts[RIGHT_ELBOW, 1])))

    head: TrackerPose | None = None
    head_has_position = False
    if head_yaw_deg is not None:
        if float(kpts[NOSE, 2]) >= cfg.min_head_visibility:
            x, y, z = to_vr(float(kpts[NOSE, 0]), float(kpts[NOSE, 1]))
            # VRChat expects the head root/neck-ish reference, a bit above the nose landmark.
            head_pos = (x, y + cfg.head_height_offset_m, z)
            head = TrackerPose(position=head_pos, rotation=(0.0, float(head_yaw_deg), 0.0))
            head_has_position = True
        else:
            head = _head_rotation_only(head_yaw_deg)

    return TrackerSolution(
        poses=poses,
        head=head,
        head_has_position=head_has_position,
        mode="full_body",
        meters_per_pixel=mpp,
        reasons=reasons,
    )