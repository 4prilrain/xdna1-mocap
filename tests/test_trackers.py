"""Unit tests for the monocular 2.5D tracker solver."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from xdna1_mocap.trackers import (
    BodyCalibrator,
    TrackerCalibration,
    estimate_yaw_from_coco,
    solve_trackers,
)


def make_detection() -> SimpleNamespace:
    """Facing-camera synthetic person, 1280x720 frame.

    Subject's left side is image right (x > 640), matching an un-mirrored image.
    Box: x 400..880, y 60..660 -> height 600 px; with height 1.75 m, mpp = 1.75/600.
    """
    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[:, 2] = 0.9

    def setp(idx: int, x: float, y: float, vis: float | None = None) -> None:
        kpts[idx, 0] = x
        kpts[idx, 1] = y
        if vis is not None:
            kpts[idx, 2] = vis

    setp(0, 640, 100)   # nose
    setp(1, 690, 85)    # left eye (subject left, image right)
    setp(2, 590, 85)    # right eye
    setp(3, 720, 95)    # left ear
    setp(4, 560, 95)    # right ear
    setp(5, 780, 180)   # left shoulder
    setp(6, 500, 180)   # right shoulder
    setp(7, 830, 270)   # left elbow
    setp(8, 450, 270, 0.2)  # right elbow low visibility -> omitted
    setp(11, 750, 360)  # left hip
    setp(12, 530, 360)  # right hip
    setp(13, 730, 500)  # left knee
    setp(14, 550, 500)  # right knee
    setp(15, 720, 640)  # left ankle
    setp(16, 560, 640)  # right ankle
    return SimpleNamespace(xyxy=(400.0, 60.0, 880.0, 660.0), score=0.9, keypoints=kpts)


class TrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.det = make_detection()
        self.shape = (720, 1280, 3)
        self.calib = TrackerCalibration(user_height_m=1.75)

    def test_full_body_positions(self) -> None:
        sol = solve_trackers(self.det, self.shape, self.calib, head_yaw_deg=15.0)
        self.assertEqual(sol.mode, "full_body")
        self.assertEqual(set(sol.poses), {1, 2, 3, 4, 5, 6, 7})
        mpp = 1.75 / 600.0
        self.assertAlmostEqual(sol.meters_per_pixel, mpp, places=6)

        hip = sol.poses[1].position
        self.assertAlmostEqual(hip[0], 0.0, places=4)
        self.assertAlmostEqual(hip[1], (660 - 360) * mpp, places=4)
        self.assertAlmostEqual(hip[2], 0.0, places=4)

        chest = sol.poses[2].position
        self.assertAlmostEqual(chest[1], (660 - 180) * mpp, places=4)
        self.assertAlmostEqual(chest[0], 0.0, places=4)

        left_foot = sol.poses[3].position
        self.assertAlmostEqual(left_foot[0], (720 - 640) * mpp, places=4)
        self.assertGreater(left_foot[0], 0.0)
        right_foot = sol.poses[4].position
        self.assertAlmostEqual(right_foot[0], (560 - 640) * mpp, places=4)
        self.assertLess(right_foot[0], 0.0)

        self.assertNotIn(8, sol.poses)  # low-visibility right elbow omitted
        left_elbow = sol.poses[7].position
        self.assertAlmostEqual(left_elbow[0], (830 - 640) * mpp, places=4)
        self.assertAlmostEqual(left_elbow[1], (660 - 270) * mpp, places=4)

        # All body rotations stay zero.
        for pose in sol.poses.values():
            self.assertEqual(pose.rotation, (0.0, 0.0, 0.0))

        self.assertIsNotNone(sol.head)
        assert sol.head is not None
        self.assertTrue(sol.head_has_position)
        self.assertAlmostEqual(sol.head.rotation[1], 15.0, places=4)
        self.assertAlmostEqual(sol.head.position[0], 0.0, places=4)
        self.assertAlmostEqual(sol.head.position[1], (660 - 100) * mpp + 0.08, places=4)

    def test_partial_body_falls_back_to_head_only(self) -> None:
        det = make_detection()
        det.keypoints[15, 2] = 0.05  # left ankle hidden
        sol = solve_trackers(det, self.shape, self.calib)
        self.assertEqual(sol.mode, "head_only")
        self.assertEqual(sol.poses, {})
        self.assertFalse(sol.head_has_position)
        self.assertIsNotNone(sol.head)
        assert sol.head is not None
        self.assertEqual(sol.head.rotation[0], 0.0)
        self.assertTrue(any("left_ankle" in r for r in sol.reasons))
        self.assertEqual(sol.head.position, (0.0, 0.0, 0.0))

    def test_border_touching_box_falls_back(self) -> None:
        det = make_detection()
        det.xyxy = (0.0, 60.0, 880.0, 660.0)
        sol = solve_trackers(det, self.shape, self.calib)
        self.assertEqual(sol.mode, "head_only")
        self.assertTrue(any("border" in r for r in sol.reasons))

    def test_coco_yaw(self) -> None:
        kpts = make_detection().keypoints.copy()
        kpts[0, 0] = 670.0  # nose 30 px right of eye midpoint 640; eye dist 100
        yaw = estimate_yaw_from_coco(kpts)
        self.assertIsNotNone(yaw)
        assert yaw is not None
        self.assertGreater(yaw, 20.0)
        self.assertLess(yaw, 60.0)
        self.assertAlmostEqual(estimate_yaw_from_coco(kpts, mirror=True), -yaw, places=4)

        kpts[1, 2] = 0.1
        self.assertIsNone(estimate_yaw_from_coco(kpts))

    def test_head_only_uses_face_yaw_when_provided(self) -> None:
        det = make_detection()
        det.keypoints[15, 2] = 0.0
        sol = solve_trackers(det, self.shape, self.calib, head_yaw_deg=-33.3)
        self.assertEqual(sol.mode, "head_only")
        assert sol.head is not None
        self.assertAlmostEqual(sol.head.rotation[1], -33.3, places=4)
        self.assertFalse(sol.head_has_position)

    def test_invalid_detection(self) -> None:
        with self.assertRaises(TypeError):
            solve_trackers(object(), self.shape, self.calib)
        bad = SimpleNamespace(xyxy=(0, 0, 10, 10), keypoints=np.zeros((5, 3)))
        with self.assertRaises(ValueError):
            solve_trackers(bad, self.shape, self.calib)

    def test_lateral_motion_preserved_with_frame_center_origin(self) -> None:
        det = make_detection()
        det.xyxy = (500.0, 60.0, 980.0, 660.0)
        det.keypoints[:, 0] += 100.0
        sol = solve_trackers(det, self.shape, self.calib, head_yaw_deg=0.0)
        mpp = 1.75 / 600.0
        self.assertAlmostEqual(sol.poses[1].position[0], 100.0 * mpp, places=4)
        self.assertGreater(sol.poses[1].position[0], 0.0)

    def test_fixed_geometry_overrides(self) -> None:
        sol = solve_trackers(
            self.det, self.shape, self.calib, head_yaw_deg=0.0,
            meters_per_pixel=0.01, ground_y_px=680.0, origin_x_px=300.0,
        )
        self.assertEqual(sol.mode, "full_body")
        self.assertAlmostEqual(sol.meters_per_pixel, 0.01, places=6)
        hip = sol.poses[1].position
        self.assertAlmostEqual(hip[0], (640.0 - 300.0) * 0.01, places=4)
        self.assertAlmostEqual(hip[1], (680.0 - 360.0) * 0.01, places=4)
        foot = sol.poses[3].position
        self.assertAlmostEqual(foot[1], (680.0 - 640.0) * 0.01, places=4)

    def test_body_calibrator_uses_p90_torso_and_freezes_geometry(self) -> None:
        cal = BodyCalibrator(target_frames=10, calibration=self.calib)
        bent = make_detection()
        bent.keypoints[5, 1] = 344.0
        bent.keypoints[6, 1] = 344.0  # shoulders near hips -> foreshortened torso
        # Nine upright frames and one bent frame: p90 must ignore the bent sample.
        self.assertIsNone(cal.add(bent, self.shape))
        self.assertEqual(cal.progress, (1, 10))
        geo = None
        for _ in range(9):
            geo = cal.add(self.det, self.shape)
        self.assertIsNotNone(geo)
        assert geo is not None
        self.assertTrue(cal.ready)
        torso_px = 180.0  # shoulder midpoint y=180, hip midpoint y=360
        expected_mpp = (1.75 * 0.2857) / torso_px
        self.assertAlmostEqual(geo.meters_per_pixel, expected_mpp, places=6)
        self.assertAlmostEqual(geo.origin_x_px, 640.0, places=3)
        self.assertAlmostEqual(geo.ground_y_px, 640.0 + 0.05 / expected_mpp, places=2)
        self.assertEqual(geo.torso_px, torso_px)
        self.assertEqual(geo.samples, 10)
        # Subsequent frames reuse the frozen geometry without adding samples.
        self.assertIs(cal.add(self.det, self.shape), geo)
        self.assertEqual(cal.progress, (10, 10))

    def test_body_calibrator_rejects_incomplete_body(self) -> None:
        cal = BodyCalibrator(target_frames=2, calibration=self.calib)
        det = make_detection()
        det.keypoints[15, 2] = 0.05
        self.assertIsNone(cal.add(det, self.shape))
        self.assertEqual(cal.progress, (0, 2))

    def test_to_dict(self) -> None:
        sol = solve_trackers(self.det, self.shape, self.calib, head_yaw_deg=5.0)
        d = sol.to_dict()
        self.assertEqual(d["mode"], "full_body")
        self.assertEqual(d["trackers"]["1"], "hip")
        self.assertIn("7", d["trackers"])
        self.assertAlmostEqual(d["head_yaw_deg"], 5.0, places=2)


if __name__ == "__main__":
    unittest.main()