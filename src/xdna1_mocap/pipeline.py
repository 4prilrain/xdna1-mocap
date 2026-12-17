"""End-to-end per-frame pipeline: pose -> trackers + face -> expressions -> OSC."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from vrc_osc import OscClient, TrackerPose, send_trackers

from .expressions import ExpressionMapper, estimate_head_yaw, raw_metrics
from .trackers import (
    BodyCalibrator,
    BodyGeometry,
    TrackerCalibration,
    TrackerSolution,
    estimate_yaw_from_coco,
    solve_trackers,
)

__all__ = ["PipelineConfig", "FrameObservation", "FrameResult", "MocapPipeline", "annotate_frame"]


@dataclass
class PipelineConfig:
    enable_trackers: bool = True
    enable_face_blob: bool = True
    user_height_m: float = 1.75
    mirror: bool = False
    # Face ROI heuristic from COCO head keypoints (pixels):
    face_side_eye_factor: float = 3.0
    face_side_ear_factor: float = 1.25
    face_side_min: float = 160.0
    face_side_frac_max: float = 0.95
    face_center_override: tuple[float, float] | None = None
    face_side_override: float | None = None
    face_presence_min: float = 10.0
    face_calib_frames: int = 0
    yaw_offset_deg: float = 0.0
    smooth_alpha: float = 0.5  # 1.0 = no smoothing, lower = smoother/slower
    body_calib_frames: int = 0  # upright full-body samples; 0 = legacy per-frame bbox scale
    subject_tracking: bool = True  # prefer central, large, temporally consistent person
    subject_center_sigma: float = 0.22  # horizontal centrality prior (fraction of width)
    subject_min_bottom: float = 0.50  # prefer feet in the lower half (foreground subject)
    subject_hold_frames: int = 5  # reuse last subject box across short detector dropouts


@dataclass
class FrameObservation:
    """NPU-stage outputs for one frame, computed ahead of the CPU 3D stage."""

    detection: Any = None
    pose_score: float = 0.0
    face_result: Any = None
    face_center_side: tuple[float, float, float] | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class FrameResult:
    timestamp: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    pose_score: float = 0.0
    detection: Any = None
    tracker_solution: TrackerSolution | None = None
    face_result: Any = None
    face_center_side: tuple[float, float, float] | None = None
    expressions: dict[str, float] | None = None
    face_payload_len: int = 0
    sent_messages: int = 0
    calibrating: bool = False
    calibration_progress: tuple[int, int] = (0, 0)
    body_calibrating: bool = False
    body_calibration_progress: tuple[int, int] = (0, 0)
    body_geometry: dict[str, Any] | None = None
    reasons: list[str] = field(default_factory=list)


class MocapPipeline:
    """Combines injected pose/face estimators with the tracker solver and OSC output.

    ``pose_estimator`` must have ``predict(frame_bgr)`` -> list of detections with
    ``xyxy``, ``score``, ``keypoints`` (17,3); ``face_estimator`` must have
    ``detect(frame_bgr, center=..., side=...)`` -> object with ``presence`` and
    ``points_frame`` (468,3). Passing ``osc=None`` runs everything without sending.
    """

    def __init__(
        self,
        pose_estimator: Any = None,
        face_estimator: Any = None,
        osc: OscClient | None = None,
        config: PipelineConfig | None = None,
        tracker_calibration: TrackerCalibration | None = None,
        mapper: ExpressionMapper | None = None,
        pose3d: Any = None,
        solver3d: Any = None,
    ):
        self.pose = pose_estimator
        self.face = face_estimator
        self.osc = osc
        self.config = config or PipelineConfig()
        self.pose3d = pose3d
        if pose3d is not None and solver3d is None:
            from .pose3d import Pose3DSolver, Pose3DSolverConfig

            solver3d = Pose3DSolver(Pose3DSolverConfig(smooth_alpha=self.config.smooth_alpha))
        self.solver3d = solver3d
        self.tracker_calibration = tracker_calibration or TrackerCalibration(
            user_height_m=self.config.user_height_m
        )
        self.mapper = mapper or ExpressionMapper()
        self._calib_samples: list[dict[str, float]] = []
        self._yaw_samples: list[float] = []
        self._calib_ready = self.config.face_calib_frames <= 0
        self._yaw_offset = float(self.config.yaw_offset_deg)
        self._prev_expr: dict[str, float] = {}
        self._prev_yaw: float | None = None
        self._face_lost_sent = False
        self._last_subject_center: tuple[float, float] | None = None
        self._last_subject_det: Any = None
        self._subject_missing = 0
        self._body_calibrator: BodyCalibrator | None = None
        self._body_geometry: BodyGeometry | None = None
        if pose3d is None and self.config.body_calib_frames > 0:
            self._body_calibrator = BodyCalibrator(
                target_frames=self.config.body_calib_frames,
                calibration=self.tracker_calibration,
            )

    # ------------------------------------------------------------------ helpers
    def _select_subject(self, dets: list[Any], frame_shape: tuple[int, ...]) -> Any:
        """Pick the mocap subject among crowd detections, not just max confidence.

        Favours confidence, foreground placement (feet in the lower part of the
        frame), horizontal centrality, box size, and temporal continuity. Short
        detector dropouts hold the previous subject box instead of jumping to a
        background bystander.
        """
        height = max(1, int(frame_shape[0]))
        width = max(1, int(frame_shape[1]))
        cfg = self.config
        sigma = max(0.05, float(cfg.subject_center_sigma))
        items: list[tuple[Any, float, float, float, bool, bool]] = []
        for det in dets:
            try:
                x1, y1, x2, y2 = [float(v) for v in det.xyxy]
            except Exception:
                continue
            bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
            cx, cy = (x1 + x2) * 0.5 / width, (y1 + y2) * 0.5 / height
            score = float(np.clip(float(getattr(det, "score", 0.0)), 0.0, 1.0))
            center_prior = math.exp(-0.5 * ((cx - 0.5) / sigma) ** 2)
            bottom_prior = 0.3 + 0.7 * float(np.clip((y2 / height - 0.50) / 0.40, 0.0, 1.0))
            top_crop = 0.5 if y1 < 0.03 * height else 1.0
            edge_pen = 0.5 if (x1 <= 0.01 * width or x2 >= 0.99 * width) else 1.0
            size_w = 0.4 + min(1.0, bh / height)
            base = (score ** 2) * center_prior * bottom_prior * size_w * top_crop * edge_pen
            foreground = y2 >= cfg.subject_min_bottom * height
            plausible = foreground and abs(cx - 0.5) <= 0.30 and bh >= 0.15 * height
            items.append((det, base, cx, cy, foreground, plausible))

        if not items:
            return dets[0]

        # Prefer foreground candidates when at least one exists; fall back to all.
        foreground_pool = [it for it in items if it[4]]
        pool = foreground_pool if foreground_pool else items
        plausible_pool = [it for it in items if it[5]]

        def pick(cands: list[tuple[Any, float, float, float, bool, bool]], gate: bool) -> tuple[Any, float, float]:
            best: tuple[Any, float, float] | None = None
            best_w = -1.0
            for det, base, cx, cy, _, _ in cands:
                weight = base
                if gate and self._last_subject_center is not None:
                    dx = cx - self._last_subject_center[0]
                    dy = cy - self._last_subject_center[1]
                    weight *= 0.25 + 0.75 * math.exp(-0.5 * ((dx / 0.14) ** 2 + (dy / 0.14) ** 2))
                if weight > best_w:
                    best_w = weight
                    best = (det, cx, cy)
            assert best is not None
            return best

        if self._last_subject_center is not None and self._last_subject_det is not None:
            gated = []
            for det, base, cx, cy, _, _ in pool:
                dx = cx - self._last_subject_center[0]
                dy = cy - self._last_subject_center[1]
                if dx * dx + dy * dy <= 0.22 ** 2:
                    gated.append((det, base, cx, cy, True, True))
            if gated:
                det, cx, cy = pick(gated, gate=True)
                self._last_subject_center = (cx, cy)
                self._last_subject_det = det
                self._subject_missing = 0
                return det
            hold = max(0, int(cfg.subject_hold_frames))
            if self._subject_missing < hold:
                self._subject_missing += 1
                return self._last_subject_det
            # After a dropout, only reacquire a plausible central foreground
            # person; otherwise keep holding briefly instead of locking onto an
            # edge bystander in a crowd scene.
            if plausible_pool:
                det, cx, cy = pick(plausible_pool, gate=False)
            elif self._subject_missing < hold + 40:
                self._subject_missing += 1
                return self._last_subject_det
            else:
                det, cx, cy = pick(pool, gate=False)
            self._last_subject_center = (cx, cy)
            self._last_subject_det = det
            self._subject_missing = 0
            return det

        det, cx, cy = pick(pool, gate=False)
        self._last_subject_center = (cx, cy)
        self._last_subject_det = det
        self._subject_missing = 0
        return det

    def _face_roi(self, frame_shape: tuple[int, ...], det: Any) -> tuple[float, float, float]:
        cfg = self.config
        height, width = int(frame_shape[0]), int(frame_shape[1])
        center: tuple[float, float] | None = None
        side: float | None = None

        if det is not None:
            try:
                k = np.asarray(det.keypoints, dtype=np.float32)
            except AttributeError:
                k = np.zeros((0, 3), np.float32)
            if k.shape[0] >= 5:
                vis_idx = [i for i in (0, 1, 2, 3, 4) if k[i, 2] >= 0.4]
                if vis_idx:
                    pts = k[vis_idx, :2]
                    center = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
                    eye_dist = 0.0
                    if min(k[1, 2], k[2, 2]) >= 0.4:
                        eye_dist = float(np.linalg.norm(k[1, :2] - k[2, :2]))
                    ear_dist = 0.0
                    if min(k[3, 2], k[4, 2]) >= 0.4:
                        ear_dist = float(np.linalg.norm(k[3, :2] - k[4, :2]))
                    side = max(
                        cfg.face_side_eye_factor * eye_dist,
                        cfg.face_side_ear_factor * ear_dist,
                        cfg.face_side_min,
                    )

        if cfg.face_center_override is not None:
            center = (float(cfg.face_center_override[0]), float(cfg.face_center_override[1]))
        if cfg.face_side_override is not None:
            side = float(cfg.face_side_override)
        if center is None:
            center = (width * 0.5, height * 0.5)
        if side is None:
            side = min(height, width) * 0.6
        max_side = min(height, width) * cfg.face_side_frac_max
        side = float(min(max(side, cfg.face_side_min), max(max_side, cfg.face_side_min)))
        return center[0], center[1], side

    def _smooth_expressions(self, raw: dict[str, float]) -> dict[str, float]:
        alpha = float(self.config.smooth_alpha)
        alpha = 0.0 if alpha < 0 else 1.0 if alpha > 1 else alpha
        out: dict[str, float] = {}
        for key, value in raw.items():
            prev = self._prev_expr.get(key, value)
            out[key] = round(alpha * float(value) + (1.0 - alpha) * float(prev), 4)
        self._prev_expr = dict(out)
        return out

    def _smooth_yaw(self, yaw: float) -> float:
        alpha = float(self.config.smooth_alpha)
        alpha = 0.0 if alpha < 0 else 1.0 if alpha > 1 else alpha
        if self._prev_yaw is None:
            self._prev_yaw = float(yaw)
        else:
            self._prev_yaw = alpha * float(yaw) + (1.0 - alpha) * self._prev_yaw
        return float(self._prev_yaw)

    # ------------------------------------------------------------------ main
    def observe_frame(self, frame_bgr: np.ndarray) -> FrameObservation:
        """Run the front-end (NPU pose / face detect) for one frame.

        This stage has no dependency on expression/calibration state, so a
        worker thread can run frame N+1's NPU work while the main thread runs
        frame N's CPU 3D model.  ``_select_subject`` tracking state is advanced
        here in frame order; no other thread calls it.
        """
        cfg = self.config
        obs = FrameObservation()

        # 1) Pose
        det = None
        t0 = time.perf_counter()
        if self.pose is not None:
            dets = self.pose.predict(frame_bgr) or []
            if dets:
                if cfg.subject_tracking:
                    det = self._select_subject(dets, frame_bgr.shape)
                else:
                    det = max(dets, key=lambda d: float(getattr(d, "score", 0.0)))
                obs.pose_score = float(getattr(det, "score", 0.0))
        obs.timings_ms["pose"] = (time.perf_counter() - t0) * 1000.0
        obs.detection = det

        # 2) Face crop + inference
        t0 = time.perf_counter()
        if self.face is not None:
            cx, cy, side = self._face_roi(frame_bgr.shape, det)
            obs.face_center_side = (cx, cy, side)
            obs.face_result = self.face.detect(frame_bgr, center=(cx, cy), side=side)
        obs.timings_ms["face"] = (time.perf_counter() - t0) * 1000.0
        return obs

    def process_frame(
        self, frame_bgr: np.ndarray, observation: FrameObservation | None = None
    ) -> FrameResult:
        cfg = self.config
        result = FrameResult(timestamp=time.time())
        t_start = time.perf_counter()
        obs = observation if observation is not None else self.observe_frame(frame_bgr)
        det = obs.detection
        result.detection = det
        result.pose_score = obs.pose_score
        result.timings_ms["pose"] = float(obs.timings_ms.get("pose", 0.0))
        result.face_center_side = obs.face_center_side

        # 1) Face expression/calibration (stateful, main thread only)
        face_yaw: float | None = None
        t0 = time.perf_counter()
        if self.face is not None and obs.face_result is not None:
            face_res = obs.face_result
            result.face_result = face_res
            if float(face_res.presence) >= cfg.face_presence_min:
                pts = np.asarray(face_res.points_frame, dtype=np.float32)
                raw_yaw = estimate_head_yaw(pts, mirror=cfg.mirror)
                if not self._calib_ready:
                    try:
                        self._calib_samples.append(raw_metrics(pts, mirror=cfg.mirror))
                    except ValueError as exc:
                        result.reasons.append(f"face metrics: {exc}")
                    self._yaw_samples.append(raw_yaw)
                    result.calibrating = True
                    result.calibration_progress = (len(self._calib_samples), cfg.face_calib_frames)
                    if len(self._calib_samples) >= cfg.face_calib_frames:
                        self.mapper.calibrate_from_samples(self._calib_samples)
                        self._yaw_offset = float(np.median(self._yaw_samples))
                        self._calib_ready = True
                        # This frame was still a calibration frame (no blob sent);
                        # expression output starts on the next frame.
                else:
                    face_yaw = self._smooth_yaw(
                        float(np.clip(raw_yaw - self._yaw_offset, -65.0, 65.0))
                    )
                    raw_expr = self.mapper.map(pts, mirror=cfg.mirror)
                    result.expressions = self._smooth_expressions(raw_expr)
                    result.face_payload_len = 102
            else:
                result.reasons.append(f"face presence {float(face_res.presence):.1f} < {cfg.face_presence_min}")
        result.timings_ms["face"] = float(obs.timings_ms.get("face", 0.0)) + (
            time.perf_counter() - t0
        ) * 1000.0

        # 3) Tracker solve
        t0 = time.perf_counter()
        if det is not None:
            if self.pose3d is not None:
                hmr = self.pose3d.infer(frame_bgr, getattr(det, "xyxy"))
                result.timings_ms["pose3d"] = float(getattr(hmr, "inference_ms", 0.0))
                solution = self.solver3d.solve(hmr.joints_cam)
            elif self._body_calibrator is not None and self._body_geometry is None:
                geo = self._body_calibrator.add(det, frame_bgr.shape)
                result.body_calibrating = True
                result.body_calibration_progress = self._body_calibrator.progress
                if geo is not None:
                    self._body_geometry = geo
                    result.body_geometry = geo.to_dict()
                yaw = face_yaw if face_yaw is not None else estimate_yaw_from_coco(
                    det.keypoints, mirror=cfg.mirror
                )
                solution = TrackerSolution(
                    poses={},
                    head=TrackerPose(position=(0.0, 0.0, 0.0), rotation=(0.0, yaw, 0.0))
                    if yaw is not None else None,
                    head_has_position=False,
                    mode="calibrating",
                    reasons=["body calibration: keep full body visible"],
                )
            else:
                solution = solve_trackers(
                    det,
                    frame_bgr.shape,
                    calibration=self.tracker_calibration,
                    head_yaw_deg=face_yaw,
                    mirror=cfg.mirror,
                    fixed_geometry=self._body_geometry,
                )
        elif face_yaw is not None:
            solution = TrackerSolution(
                poses={},
                head=TrackerPose(position=(0.0, 0.0, 0.0), rotation=(0.0, face_yaw, 0.0)),
                head_has_position=False,
                mode="head_only",
                reasons=["no pose detection; using face yaw"],
            )
        else:
            solution = TrackerSolution(mode="none", reasons=["no pose or face available"])
        result.tracker_solution = solution
        result.timings_ms["solve"] = (time.perf_counter() - t0) * 1000.0

        # 4) OSC output
        t0 = time.perf_counter()
        if self.osc is not None:
            result.sent_messages += self._send_osc(result, solution)
        result.timings_ms["send"] = (time.perf_counter() - t0) * 1000.0
        result.timings_ms["total"] = (time.perf_counter() - t_start) * 1000.0
        return result

    def _send_osc(self, result: FrameResult, solution: TrackerSolution) -> int:
        cfg = self.config
        osc = self.osc
        assert osc is not None
        sent = 0
        if cfg.enable_trackers:
            if solution.poses:
                head_arg = solution.head if solution.head_has_position else None
                send_trackers(osc, solution.poses, head=head_arg)
                sent += len(solution.poses) * 2 + (2 if head_arg is not None else 0)
                if solution.head is not None and not solution.head_has_position:
                    osc.send("/tracking/trackers/head/rotation", 0.0, float(solution.head.rotation[1]), 0.0)
                    sent += 1
            elif solution.head is not None and solution.head_has_position:
                send_trackers(osc, {}, head=solution.head)
                sent += 2
            elif solution.head is not None:
                osc.send("/tracking/trackers/head/rotation", 0.0, float(solution.head.rotation[1]), 0.0)
                sent += 1

        if cfg.enable_face_blob:
            if result.expressions is not None:
                osc.send_face(result.expressions)
                result.face_payload_len = 102
                sent += 1
                self._face_lost_sent = False
            elif not result.calibrating and result.face_result is not None and not self._face_lost_sent:
                # Face lost after having been active: send a neutral 102-byte blob once.
                osc.send_face({})
                sent += 1
                self._face_lost_sent = True
        return sent


def annotate_frame(frame_bgr: np.ndarray, result: FrameResult, extra_text: str | None = None) -> np.ndarray:
    """Draw pose, face landmarks and a compact HUD for preview images."""
    from facemesh_xint8 import annotate_landmarks
    from xdna1_pose import annotate

    vis = frame_bgr.copy()
    if result.detection is not None:
        vis = annotate(vis, [result.detection], copy=False)
    if result.face_result is not None:
        vis = annotate_landmarks(vis, result.face_result, color=(0, 255, 0), copy=False)
    lines = []
    sol = result.tracker_solution
    lines.append(f"mode={sol.mode if sol else 'none'} sent={result.sent_messages}")
    if sol is not None and sol.head is not None:
        lines.append(f"head_yaw={sol.head.rotation[1]:.1f}deg")
    if result.face_result is not None:
        lines.append(f"face_presence={result.face_result.presence:.1f}")
    if result.calibrating:
        lines.append(f"face calibrating {result.calibration_progress[0]}/{result.calibration_progress[1]}")
    if result.expressions:
        top = sorted(result.expressions.items(), key=lambda kv: -kv[1])[:3]
        lines.append(" ".join(f"{k}={v:.2f}" for k, v in top))
    if extra_text:
        lines.append(extra_text)
    for i, line in enumerate(lines):
        y = 24 + i * 22
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis