"""Monocular 2.5D body-tracker solver for VRChat OSC trackers.

This is a deliberately simple, explainable baseline:

* Full-body mode requires shoulders, hips, knees and ankles visible and the
  person box not touching the frame border. Scale comes from ``user_height_m``
  divided by the box height; positions are metres with +Y up and the hip
  centered at X=0. Z is 0 for every tracker: single-camera depth is not solved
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
from typing import Any

import numpy as np

from vrc_osc.trackers import TRACKER_ROLES, TrackerPose

__all__ = [
    "TrackerCalibration",
    "TrackerSolution",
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

    # Alias kept for readability at call sites.
    @property
    def min_visibility(self) -> float:
        return self.min_full_body_visibility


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


def solve_trackers(
    detection: Any,
    frame_shape: tuple[int, ...],
    calibration: TrackerCalibration | None = None,
    head_yaw_deg: float | None = None,
    *,
    mirror: bool = False,
    force_full_body: bool = False,
) -> TrackerSolution:
    """Turn a COCO-17 person detection into VRChat OSC tracker poses."""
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
    reasons: list[str] = []
    required_vis = kpts[list(_FULL_BODY_REQUIRED), 2]
    if float(required_vis.min()) < cfg.min_visibility:
        for idx in _FULL_BODY_REQUIRED:
            if float(kpts[idx, 2]) < cfg.min_visibility:
                reasons.append(f"low visibility: {_KEYPOINT_NAMES[idx]}={float(kpts[idx, 2]):.2f}")
    bbox = None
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
        inside = True
        for idx in _FULL_BODY_REQUIRED:
            x, y = float(kpts[idx, 0]), float(kpts[idx, 1])
            if x < 0 or x >= width or y < 0 or y >= height:
                inside = False
                break
        if not inside:
            reasons.append("body keypoint outside frame")
    else:
        box_h = 0.0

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

    # ---------- full body positions ----------
    x1, y1, x2, y2 = bbox  # type: ignore[misc]
    box_h = max(1.0, y2 - y1)
    mpp = float(cfg.user_height_m) / box_h
    hip_x = float(0.5 * (kpts[LEFT_HIP, 0] + kpts[RIGHT_HIP, 0]))
    ground_y = float(y2)

    def to_vr(px: float, py: float, z: float = 0.0) -> tuple[float, float, float]:
        return (
            (float(px) - hip_x) * mpp,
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