"""Tests for the InstantHMR preprocessing and 3D tracker solver."""
from __future__ import annotations

import unittest

import numpy as np

from xdna1_mocap.pipeline import MocapPipeline, PipelineConfig
from xdna1_mocap.pose3d import (
    MHR,
    HmrResult,
    Pose3DSolver,
    Pose3DSolverConfig,
    preprocess_instanthmr,
)


def make_t_space_joints() -> np.ndarray:
    """70 joints in tracking space (+Y up, +Z person-forward, +X anatomical right)."""
    pts = np.zeros((70, 3), dtype=np.float64)
    pts[MHR["left_hip"]] = (-0.10, 1.00, 0.0)
    pts[MHR["right_hip"]] = (0.10, 1.00, 0.0)
    pts[MHR["left_knee"]] = (-0.10, 0.55, 0.0)
    pts[MHR["right_knee"]] = (0.10, 0.55, 0.0)
    pts[MHR["left_ankle"]] = (-0.10, 0.05, 0.0)
    pts[MHR["right_ankle"]] = (0.10, 0.05, 0.0)
    pts[MHR["left_shoulder"]] = (-0.18, 1.45, 0.0)
    pts[MHR["right_shoulder"]] = (0.18, 1.45, 0.0)
    pts[MHR["left_elbow"]] = (-0.25, 1.20, 0.0)
    pts[MHR["right_elbow"]] = (0.25, 1.20, 0.0)
    pts[MHR["left_ear"]] = (-0.07, 1.62, 0.0)
    pts[MHR["right_ear"]] = (0.07, 1.62, 0.0)
    pts[MHR["left_eye"]] = (-0.03, 1.60, 0.08)
    pts[MHR["right_eye"]] = (0.03, 1.60, 0.08)
    pts[MHR["nose"]] = (0.0, 1.62, 0.10)
    pts[MHR["neck"]] = (0.0, 1.50, 0.0)
    pts[MHR["left_big_toe_tip"]] = (-0.08, 0.02, 0.15)
    pts[MHR["left_small_toe_tip"]] = (-0.12, 0.02, 0.15)
    pts[MHR["left_heel"]] = (-0.10, 0.03, -0.05)
    pts[MHR["right_big_toe_tip"]] = (0.08, 0.02, 0.15)
    pts[MHR["right_small_toe_tip"]] = (0.12, 0.02, 0.15)
    pts[MHR["right_heel"]] = (0.10, 0.03, -0.05)
    return pts


def to_camera(pts_t: np.ndarray) -> np.ndarray:
    """Tracking space -> InstantHMR camera frame (X right, Y down, Z away)."""
    return np.column_stack([-pts_t[:, 0], -pts_t[:, 1], -pts_t[:, 2]]).astype(np.float32)


def rotate_y(pts: np.ndarray, deg: float) -> np.ndarray:
    th = np.radians(deg)
    c, s = float(np.cos(th)), float(np.sin(th))
    r = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return pts @ r.T


class Pose3DTest(unittest.TestCase):
    def test_preprocess_shape_and_bbox(self) -> None:
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        img, cliff = preprocess_instanthmr(frame, (400, 100, 800, 620))
        self.assertEqual(img.shape, (1, 3, 224, 224))
        self.assertEqual(img.dtype, np.float32)
        self.assertEqual(cliff.shape, (1, 3))
        self.assertAlmostEqual(float(cliff[0, 0]), 2 * (600 / 1280) - 1, places=4)
        self.assertAlmostEqual(float(cliff[0, 1]), 2 * (360 / 720) - 1, places=4)
        self.assertAlmostEqual(float(cliff[0, 2]), 520 / 1280, places=4)
        with self.assertRaises(ValueError):
            preprocess_instanthmr(frame, (10, 10, 10, 100))

    def test_facing_camera_identity_and_positions(self) -> None:
        solver = Pose3DSolver(Pose3DSolverConfig(smooth_alpha=1.0, foot_lock=False, anchor_origin=False))
        sol = solver.solve(to_camera(make_t_space_joints()))
        self.assertEqual(sol.mode, "full_body_3d")
        self.assertTrue(sol.head_has_position)
        self.assertEqual(len(sol.poses), 8)
        hip = sol.poses[1]
        self.assertAlmostEqual(hip.position[0], 0.0, places=4)
        self.assertAlmostEqual(hip.position[1], 1.0, places=4)
        self.assertAlmostEqual(hip.position[2], 0.0, places=4)
        for angle in hip.rotation:
            self.assertAlmostEqual(angle, 0.0, places=3)
        chest = sol.poses[2]
        self.assertAlmostEqual(chest.position[1], 1.45, places=4)
        self.assertAlmostEqual(sol.poses[3].position[1], 0.05, places=4)
        self.assertAlmostEqual(sol.poses[8].position[0], 0.25, places=4)
        self.assertAlmostEqual(sol.head.position[1], 1.63, places=4)
        self.assertAlmostEqual(sol.head.position[2], 0.08, places=4)
        for angle in sol.head.rotation:
            self.assertAlmostEqual(angle, 0.0, places=3)

    def test_yaw_rotation_and_translation_with_depth(self) -> None:
        pts = rotate_y(make_t_space_joints(), 30.0) + np.array([0.5, 0.0, 0.3])
        solver = Pose3DSolver(Pose3DSolverConfig(smooth_alpha=1.0, foot_lock=False, anchor_origin=False))
        sol = solver.solve(to_camera(pts))
        hip = sol.poses[1]
        self.assertAlmostEqual(hip.rotation[1], 30.0, places=2)
        self.assertAlmostEqual(hip.position[0], 0.5, places=3)
        self.assertAlmostEqual(hip.position[2], 0.3, places=3)
        # Feet and head rotate with the body.
        self.assertAlmostEqual(sol.poses[3].rotation[1], 30.0, places=1)
        self.assertAlmostEqual(sol.head.rotation[1], 30.0, places=1)

    def test_orientation_slew_limits_single_frame_flip(self) -> None:
        solver = Pose3DSolver(
            Pose3DSolverConfig(
                smooth_alpha=1.0, max_turn_deg_per_frame=35.0, foot_lock=False, anchor_origin=False
            )
        )
        solver.solve(to_camera(make_t_space_joints()))
        back = rotate_y(make_t_space_joints(), 180.0)
        sol = solver.solve(to_camera(back))
        yaw = sol.poses[1].rotation[1]
        self.assertLessEqual(abs(yaw), 35.5)
        self.assertGreater(abs(yaw), 20.0)

    def test_origin_anchor_puts_feet_on_floor_and_tracks_relative_motion(self) -> None:
        cfg = Pose3DSolverConfig(
            smooth_alpha=1.0, foot_lock=False, anchor_origin=True, origin_calib_frames=1,
            root_smooth_alpha=1.0, root_max_step_m=10.0, root_outlier_dist_m=100.0,
        )
        solver = Pose3DSolver(cfg)
        sol = solver.solve(to_camera(make_t_space_joints()))
        self.assertAlmostEqual(sol.poses[1].position[1], 0.95, places=4)
        self.assertAlmostEqual(sol.poses[3].position[1], 0.0, places=4)
        pts = make_t_space_joints() + np.array([0.3, 0.0, 0.4])
        sol2 = solver.solve(to_camera(pts))
        self.assertAlmostEqual(sol2.poses[1].position[0], 0.3, places=3)
        self.assertAlmostEqual(sol2.poses[1].position[2], 0.4, places=3)
        self.assertAlmostEqual(sol2.poses[1].position[1], 0.95, places=3)

    def test_root_outlier_is_held_until_resync(self) -> None:
        cfg = Pose3DSolverConfig(
            smooth_alpha=1.0, foot_lock=False, anchor_origin=False,
            root_smooth_alpha=1.0, root_max_step_m=10.0, root_outlier_dist_m=1.0, root_resync_frames=3,
        )
        solver = Pose3DSolver(cfg)
        base = make_t_space_joints()
        solver.solve(to_camera(base))
        jump = base + np.array([3.0, 0.0, 0.0])
        held = solver.solve(to_camera(jump))
        self.assertAlmostEqual(held.poses[1].position[0], 0.0, places=3)
        solver.solve(to_camera(jump))
        resynced = solver.solve(to_camera(jump))
        self.assertAlmostEqual(resynced.poses[1].position[0], 3.0, places=3)

    def test_foot_lock_holds_stance_and_releases_on_lift(self) -> None:
        cfg = Pose3DSolverConfig(smooth_alpha=1.0, foot_lock=True, anchor_origin=False)
        solver = Pose3DSolver(cfg)
        pts = make_t_space_joints()
        pts[MHR["right_ankle"], 1] = 0.20  # right foot lifted, left planted
        pts[MHR["right_knee"], 1] = 0.65
        sol1 = solver.solve(to_camera(pts))
        locked_x = sol1.poses[3].position[0]
        # Jitter planted left foot horizontally within the stance lock threshold.
        pts2 = pts.copy()
        pts2[MHR["left_ankle"], 0] += 0.02
        sol2 = solver.solve(to_camera(pts2))
        self.assertAlmostEqual(sol2.poses[3].position[0], locked_x, places=5)
        # Lift left foot -> lock must release and follow raw ankle.
        pts3 = pts2.copy()
        pts3[MHR["left_ankle"], 1] = 0.35
        sol3 = solver.solve(to_camera(pts3))
        self.assertGreater(sol3.poses[3].position[1], 0.30)
        self.assertNotAlmostEqual(sol3.poses[3].position[0], locked_x, places=3)


class _FakePose:
    def __init__(self):
        from types import SimpleNamespace

        self.det = SimpleNamespace(
            xyxy=(400.0, 100.0, 800.0, 620.0), score=0.95,
            keypoints=np.zeros((17, 3), dtype=np.float32),
        )

    def predict(self, frame):
        return [self.det]


class _FakeHmr:
    def infer(self, frame, bbox):
        return HmrResult(
            joints_cam=to_camera(make_t_space_joints()),
            cam_translation=np.array([0.0, 1.0, 5.0], dtype=np.float32),
            inference_ms=12.5,
        )


class _FakeOsc:
    def __init__(self):
        self.calls = []

    def send(self, address, *args):
        self.calls.append((address, args))

    def send_face(self, values):
        self.calls.append(("/tracking/face/v1", values))


class Pipeline3DTest(unittest.TestCase):
    def test_subject_selection_prefers_central_large_person_with_continuity(self) -> None:
        from types import SimpleNamespace
        pipe = MocapPipeline(config=PipelineConfig(subject_tracking=True))
        edge = SimpleNamespace(xyxy=(1120.0, 80.0, 1240.0, 650.0), score=0.95)
        central = SimpleNamespace(xyxy=(480.0, 100.0, 800.0, 640.0), score=0.80)
        self.assertIs(pipe._select_subject([edge, central], (720, 1280, 3)), central)
        # Next frame: left bystander has a higher score, but continuity keeps the
        # nearby central person selected.
        left = SimpleNamespace(xyxy=(100.0, 80.0, 320.0, 640.0), score=0.96)
        moved = SimpleNamespace(xyxy=(500.0, 105.0, 820.0, 645.0), score=0.72)
        self.assertIs(pipe._select_subject([left, moved], (720, 1280, 3)), moved)

    def test_subject_selection_holds_through_short_dropout(self) -> None:
        from types import SimpleNamespace
        pipe = MocapPipeline(config=PipelineConfig(subject_tracking=True, subject_hold_frames=3))
        dancer = SimpleNamespace(xyxy=(500.0, 180.0, 760.0, 680.0), score=0.88)
        crowd = SimpleNamespace(xyxy=(520.0, 20.0, 700.0, 420.0), score=0.93)
        self.assertIs(pipe._select_subject([dancer, crowd], (720, 1280, 3)), dancer)
        # One frame where the dancer is missed: hold the previous subject box
        # instead of jumping to the background crowd detection.
        self.assertIs(pipe._select_subject([crowd], (720, 1280, 3)), dancer)
        # After the hold window expires, reacquire from the available detections.
        for _ in range(4):
            picked = pipe._select_subject([crowd], (720, 1280, 3))
        self.assertIs(picked, crowd)

    def test_pipeline_emits_3d_trackers_and_head_position(self) -> None:
        osc = _FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=_FakePose(),
            face_estimator=None,
            osc=osc,
            config=PipelineConfig(enable_face_blob=False, smooth_alpha=1.0),
            pose3d=_FakeHmr(),
        )
        res = pipe.process_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertEqual(res.tracker_solution.mode, "full_body_3d")
        self.assertIn("pose3d", res.timings_ms)
        self.assertAlmostEqual(res.timings_ms["pose3d"], 12.5, places=3)
        self.assertEqual(res.sent_messages, 8 * 2 + 2)
        addrs = [a for a, _ in osc.calls]
        self.assertIn("/tracking/trackers/1/position", addrs)
        self.assertIn("/tracking/trackers/1/rotation", addrs)
        self.assertIn("/tracking/trackers/head/position", addrs)
        self.assertIn("/tracking/trackers/head/rotation", addrs)

        # Summary helper exposes Z and rotation ranges for 3D mode.
        from xdna1_mocap.__main__ import _tracker_stats

        coverage, ranges, rot = _tracker_stats([res])
        self.assertEqual(coverage["1:hip"], 1)
        self.assertIn("z", ranges["1:hip"])
        self.assertIn("ry", rot["1:hip"])


if __name__ == "__main__":
    unittest.main()