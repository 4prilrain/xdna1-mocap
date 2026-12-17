"""468 MediaPipe Face Mesh landmarks -> Unified Expressions (VRChat /tracking/face/v1).

This is a geometric heuristic baseline, not a trained blendshape regressor.
It covers the expressions that can be measured reliably from 2D landmarks:
eyelid closing/widening, brow raise/lower, jaw open, mouth closed and mouth
corner pull/frown. Gaze (EyeLook*) and tongue/cheek/pucker keys stay 0 until a
better model or Extra Face Mesh landmarks are added.

Calibration: call :meth:`ExpressionMapper.calibrate_from_samples` with a few
neutral-face landmark frames (raw metrics) so the neutral face maps to ~0.
Default neutral constants are only a sensible starting point; a live neutral
calibration is strongly recommended (lighting, glasses and face shape change
the ratios).
"""
from __future__ import annotations

from statistics import median
from typing import Iterable, Mapping

import numpy as np

__all__ = [
    "DEFAULT_NEUTRAL",
    "ExpressionMapper",
    "estimate_head_yaw",
    "LANDMARK_SCHEMA",
]

# MediaPipe Face Mesh canonical indices used below (0..467).
_EYE_A = {"corners": (33, 133), "lids": (159, 145), "points": (33, 133, 159, 145)}
_EYE_B = {"corners": (362, 263), "lids": (386, 374), "points": (362, 263, 386, 374)}
_BROW_A = (70, 63, 105, 66, 107)
_BROW_B = (300, 293, 334, 296, 336)
_BROW_MID_A, _BROW_MID_B = 105, 334
_MOUTH_LEFT_CORNER, _MOUTH_RIGHT_CORNER = 61, 291
_LIP_UPPER, _LIP_LOWER = 13, 14
_NOSE_TIP = 1

# Documentation helper: what each index family means.
LANDMARK_SCHEMA = {
    "eye_a": "image-left eye group (corners 33/133, upper lid 159, lower lid 145)",
    "eye_b": "image-right eye group (corners 362/263, upper lid 386, lower lid 374)",
    "mouth": "corners 61/291, inner upper lip 13, inner lower lip 14",
    "nose_tip": "1 (used for head yaw)",
    "brows": "image-left group 70/63/105/66/107, image-right group 300/293/334/296/336",
}

DEFAULT_NEUTRAL: dict[str, float] = {
    "eye_open_left": 0.27,
    "eye_open_right": 0.27,
    "jaw_ratio": 0.03,
    "mouth_width_ratio": 0.75,
    "corner_lift_left": 0.02,
    "corner_lift_right": 0.02,
    "brow_inner_left": 0.28,
    "brow_inner_right": 0.28,
    "brow_outer_left": 0.25,
    "brow_outer_right": 0.25,
}


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if value < lo else hi if value > hi else value


def _xy(points: np.ndarray, index: int) -> np.ndarray:
    return points[index, :2].astype(np.float32, copy=False)


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _center(points: np.ndarray, indices: Iterable[int]) -> np.ndarray:
    return np.mean(np.stack([_xy(points, i) for i in indices], axis=0), axis=0)


def _eye_ratio(points: np.ndarray, eye: Mapping[str, tuple[int, ...]]) -> float:
    c1, c2 = eye["corners"]
    up, low = eye["lids"]
    width = _dist(_xy(points, c1), _xy(points, c2))
    gap = _dist(_xy(points, up), _xy(points, low))
    return gap / max(width, 1e-4)


def _brow_heights(points: np.ndarray, eye_center: np.ndarray, brow_indices: tuple[int, ...], interocular: float) -> tuple[float, float]:
    """Return (inner_height, outer_height) normalized by interocular distance."""
    face_cx = float(eye_center[0])
    xs = [(i, float(_xy(points, i)[0])) for i in brow_indices]
    inner_idx = min(xs, key=lambda item: abs(item[1] - face_cx))[0]
    outer_idx = max(xs, key=lambda item: abs(item[1] - face_cx))[0]
    eye_y = float(eye_center[1])
    inner = (eye_y - float(_xy(points, inner_idx)[1])) / max(interocular, 1e-4)
    outer = (eye_y - float(_xy(points, outer_idx)[1])) / max(interocular, 1e-4)
    return inner, outer


def raw_metrics(points: np.ndarray, mirror: bool = False) -> dict[str, float]:
    """Compute unscaled geometric ratios from 468 landmarks (x, y in any uniform unit)."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 468 or pts.shape[1] < 2:
        raise ValueError(f"expected landmarks (468, 2+), got {pts.shape}")
    if not np.isfinite(pts[:468, :2]).all():
        raise ValueError("landmarks contain NaN/Inf")

    center_a = _center(pts, _EYE_A["points"])
    center_b = _center(pts, _EYE_B["points"])
    interocular = _dist(center_a, center_b)
    if interocular < 1e-5:
        raise ValueError("degenerate landmarks: eye centers coincide")

    # In an un-mirrored webcam image the subject's left eye is on image right.
    a_is_left = bool(center_a[0] >= center_b[0])
    if mirror:
        a_is_left = not a_is_left
    left_eye, right_eye = (_EYE_A, _EYE_B) if a_is_left else (_EYE_B, _EYE_A)
    left_brow, right_brow = (_BROW_A, _BROW_B) if a_is_left else (_BROW_B, _BROW_A)
    left_center, right_center = (center_a, center_b) if a_is_left else (center_b, center_a)
    eye_mid = 0.5 * (center_a + center_b)

    l_in, l_out = _brow_heights(pts, left_center, left_brow, interocular)
    r_in, r_out = _brow_heights(pts, right_center, right_brow, interocular)

    c61, c291 = _xy(pts, _MOUTH_LEFT_CORNER), _xy(pts, _MOUTH_RIGHT_CORNER)
    left_corner, right_corner = (c291, c61) if c61[0] >= c291[0] else (c61, c291)
    if mirror:
        left_corner, right_corner = right_corner, left_corner

    mouth_width = _dist(left_corner, right_corner)
    mid_lip_y = 0.5 * (float(_xy(pts, _LIP_UPPER)[1]) + float(_xy(pts, _LIP_LOWER)[1]))
    corner_lift_left = (mid_lip_y - float(left_corner[1])) / interocular
    corner_lift_right = (mid_lip_y - float(right_corner[1])) / interocular

    return {
        "eye_open_left": _eye_ratio(pts, left_eye),
        "eye_open_right": _eye_ratio(pts, right_eye),
        "jaw_ratio": (float(_xy(pts, _LIP_LOWER)[1]) - float(_xy(pts, _LIP_UPPER)[1])) / interocular,
        "mouth_width_ratio": mouth_width / interocular,
        "corner_lift_left": corner_lift_left,
        "corner_lift_right": corner_lift_right,
        "brow_inner_left": l_in,
        "brow_outer_left": l_out,
        "brow_inner_right": r_in,
        "brow_outer_right": r_out,
    }


def estimate_head_yaw(points: np.ndarray, mirror: bool = False) -> float:
    """Rough head yaw (degrees) from Face Mesh eye centers and nose tip."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 468:
        raise ValueError("expected 468 landmarks")
    center_a = _center(pts, _EYE_A["points"])
    center_b = _center(pts, _EYE_B["points"])
    interocular = _dist(center_a, center_b)
    if interocular < 1e-4:
        return 0.0
    eye_mid_x = 0.5 * float(center_a[0] + center_b[0])
    nose_x = float(_xy(pts, _NOSE_TIP)[0])
    yaw = float(np.degrees(np.arctan2(nose_x - eye_mid_x, 0.42 * interocular)))
    if mirror:
        yaw = -yaw
    return float(_clamp(yaw, -65.0, 65.0))


class ExpressionMapper:
    """Map 468 landmarks to a subset of Unified Expressions values in [0, 1]."""

    def __init__(self, neutral: Mapping[str, float] | None = None):
        self.neutral: dict[str, float] = dict(DEFAULT_NEUTRAL)
        if neutral:
            for key, value in neutral.items():
                if key in self.neutral:
                    self.neutral[key] = float(value)
        self._calibrated = False

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    def calibrate_from_samples(self, samples: Iterable[Mapping[str, float]]) -> dict[str, float]:
        """Set neutral from raw_metrics() samples (medians); returns the new neutral."""
        rows = list(samples)
        if not rows:
            raise ValueError("calibration needs at least one raw_metrics sample")
        keys = list(DEFAULT_NEUTRAL.keys())
        missing = [k for k in keys if any(k not in row for row in rows)]
        if missing:
            raise KeyError(f"calibration samples missing keys: {missing}")
        self.neutral = {k: float(median(float(row[k]) for row in rows)) for k in keys}
        self._calibrated = True
        return dict(self.neutral)

    def map(self, points: np.ndarray, mirror: bool = False) -> dict[str, float]:
        """Return Unified Expressions weights keyed by official tracking key names."""
        raw = raw_metrics(points, mirror=mirror)
        neut = self.neutral
        expr: dict[str, float] = {}

        # Eyes
        for side in ("Left", "Right"):
            ratio = raw[f"eye_open_{side.lower()}"]
            n = neut[f"eye_open_{side.lower()}"]
            closed = _clamp((n - ratio) / max(n - 0.10, 0.05))
            wide = _clamp((ratio - n - 0.02) / 0.12)
            expr[f"EyeClosed{side}"] = round(closed, 4)
            expr[f"EyeWide{side}"] = round(wide, 4)

        # Brows
        for side in ("Left", "Right"):
            inner = raw[f"brow_inner_{side.lower()}"]
            outer = raw[f"brow_outer_{side.lower()}"]
            n_in = neut[f"brow_inner_{side.lower()}"]
            n_out = neut[f"brow_outer_{side.lower()}"]
            expr[f"BrowInnerUp{side}"] = round(_clamp((inner - n_in) / 0.10), 4)
            expr[f"BrowOuterUp{side}"] = round(_clamp((outer - n_out) / 0.10), 4)
            delta_avg = 0.5 * ((inner - n_in) + (outer - n_out))
            expr[f"BrowLowerer{side}"] = round(_clamp(-delta_avg / 0.08), 4)

        # Jaw / mouth closed
        jaw = raw["jaw_ratio"]
        expr["JawOpen"] = round(_clamp((jaw - neut["jaw_ratio"]) / 0.32), 4)
        expr["MouthClosed"] = round(_clamp(1.0 - (jaw - neut["jaw_ratio"]) / 0.10), 4)

        # Mouth corners: pull (smile-ish) or frown
        width_term = max(0.0, (raw["mouth_width_ratio"] - neut["mouth_width_ratio"]) / max(neut["mouth_width_ratio"], 0.1))
        for side in ("Left", "Right"):
            lift = raw[f"corner_lift_{side.lower()}"]
            n_lift = neut[f"corner_lift_{side.lower()}"]
            pull = _clamp((lift - n_lift) / 0.10 + 0.5 * width_term)
            frown = _clamp(-(lift - n_lift) / 0.08)
            expr[f"MouthCornerPull{side}"] = round(pull, 4)
            expr[f"MouthFrown{side}"] = round(frown, 4)
        return expr