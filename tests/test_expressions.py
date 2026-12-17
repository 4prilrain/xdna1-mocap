"""Unit tests for 468-point face expression mapping and head yaw."""
from __future__ import annotations

import unittest

import numpy as np

from xdna1_mocap.expressions import (
    DEFAULT_NEUTRAL,
    ExpressionMapper,
    estimate_head_yaw,
    raw_metrics,
)


def make_face() -> np.ndarray:
    """Neutral synthetic face, 468 landmarks in image coordinates (y down).

    Subject's left eye (group A: 33/133/159/145) is at image right (x=280);
    subject's right eye (group B) is at x=200. Interocular = 80 px.
    """
    pts = np.zeros((468, 3), dtype=np.float32)

    def setp(idx: int, x: float, y: float) -> None:
        pts[idx, 0] = x
        pts[idx, 1] = y
        pts[idx, 2] = 0.0

    # Eye A (subject left, image right): center (280, 200), corner gap 60, lid gap 20
    for idx, (x, y) in {
        33: (310, 200), 133: (250, 200), 159: (280, 190), 145: (280, 210),
    }.items():
        setp(idx, x, y)
    # Eye B (subject right, image left): center (200, 200)
    for idx, (x, y) in {
        362: (230, 200), 263: (170, 200), 386: (200, 190), 374: (200, 210),
    }.items():
        setp(idx, x, y)

    # Brows: 40 px above eye center -> normalized brow height 0.5
    for idx, x in zip((70, 63, 105, 66, 107), (310, 295, 280, 265, 250)):
        setp(idx, x, 160)
    for idx, x in zip((300, 293, 334, 296, 336), (170, 185, 200, 215, 230)):
        setp(idx, x, 160)

    # Nose centered
    setp(1, 240, 235)

    # Mouth: corners (290, 290) subject-left and (190, 290) subject-right
    setp(61, 290, 290)
    setp(291, 190, 290)
    setp(13, 240, 288)
    setp(14, 240, 292)  # gap 4 px -> jaw_ratio 0.05
    return pts


class ExpressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.neutral_pts = make_face()
        self.neutral_raw = raw_metrics(self.neutral_pts)
        self.mapper = ExpressionMapper()
        self.mapper.calibrate_from_samples([self.neutral_raw] * 3)

    def test_raw_metrics_geometry(self) -> None:
        raw = self.neutral_raw
        self.assertAlmostEqual(raw["eye_open_left"], 20.0 / 60.0, places=4)
        self.assertAlmostEqual(raw["eye_open_right"], 20.0 / 60.0, places=4)
        self.assertAlmostEqual(raw["jaw_ratio"], 4.0 / 80.0, places=4)
        self.assertAlmostEqual(raw["mouth_width_ratio"], 100.0 / 80.0, places=4)
        self.assertAlmostEqual(raw["corner_lift_left"], 0.0, places=4)
        self.assertAlmostEqual(raw["brow_inner_left"], 40.0 / 80.0, places=4)
        self.assertAlmostEqual(raw["brow_outer_left"], 40.0 / 80.0, places=4)

    def test_neutral_maps_to_relaxed_face(self) -> None:
        expr = self.mapper.map(self.neutral_pts)
        self.assertAlmostEqual(expr["EyeClosedLeft"], 0.0, places=4)
        self.assertAlmostEqual(expr["EyeClosedRight"], 0.0, places=4)
        self.assertAlmostEqual(expr["EyeWideLeft"], 0.0, places=4)
        self.assertAlmostEqual(expr["JawOpen"], 0.0, places=4)
        self.assertAlmostEqual(expr["MouthClosed"], 1.0, places=4)
        self.assertAlmostEqual(expr["MouthCornerPullLeft"], 0.0, places=4)
        self.assertAlmostEqual(expr["MouthCornerPullRight"], 0.0, places=4)
        self.assertAlmostEqual(expr["BrowInnerUpLeft"], 0.0, places=4)
        self.assertAlmostEqual(expr["BrowLowererLeft"], 0.0, places=4)

    def test_close_only_subject_left_eye(self) -> None:
        pts = self.neutral_pts.copy()
        pts[159, 1] = 198.0
        pts[145, 1] = 202.0  # gap 4 px -> 1/15 ratio, nearly closed
        expr = self.mapper.map(pts)
        self.assertGreater(expr["EyeClosedLeft"], 0.85)
        self.assertLess(expr["EyeClosedRight"], 0.05)
        self.assertEqual(expr["EyeClosedRight"] < expr["EyeClosedLeft"], True)

    def test_wide_eyes(self) -> None:
        pts = self.neutral_pts.copy()
        pts[159, 1], pts[145, 1] = 184.0, 216.0  # gap 32 px
        pts[386, 1], pts[374, 1] = 184.0, 216.0
        expr = self.mapper.map(pts)
        self.assertGreater(expr["EyeWideLeft"], 0.5)
        self.assertGreater(expr["EyeWideRight"], 0.5)
        self.assertAlmostEqual(expr["EyeClosedLeft"], 0.0, places=4)

    def test_jaw_open(self) -> None:
        pts = self.neutral_pts.copy()
        pts[14, 1] = 332.0  # gap 44 px -> jaw_ratio 0.55
        expr = self.mapper.map(pts)
        self.assertGreater(expr["JawOpen"], 0.95)
        self.assertAlmostEqual(expr["MouthClosed"], 0.0, places=4)

    def test_smile_and_frown(self) -> None:
        smile = self.neutral_pts.copy()
        smile[61, 1] = 270.0
        smile[291, 1] = 270.0  # corners raised 20 px = 0.25 interocular
        expr = self.mapper.map(smile)
        self.assertGreater(expr["MouthCornerPullLeft"], 0.95)
        self.assertGreater(expr["MouthCornerPullRight"], 0.95)
        self.assertAlmostEqual(expr["MouthFrownLeft"], 0.0, places=4)

        frown = self.neutral_pts.copy()
        frown[61, 1] = 310.0
        frown[291, 1] = 310.0
        expr = self.mapper.map(frown)
        self.assertGreater(expr["MouthFrownLeft"], 0.95)
        self.assertAlmostEqual(expr["MouthCornerPullLeft"], 0.0, places=4)

    def test_brows_raise_and_lower(self) -> None:
        up = self.neutral_pts.copy()
        for idx in (70, 63, 105, 66, 107, 300, 293, 334, 296, 336):
            up[idx, 1] = 140.0  # 60 px above eye center
        expr = self.mapper.map(up)
        self.assertGreater(expr["BrowInnerUpLeft"], 0.95)
        self.assertGreater(expr["BrowOuterUpRight"], 0.95)
        self.assertAlmostEqual(expr["BrowLowererLeft"], 0.0, places=4)

        down = self.neutral_pts.copy()
        for idx in (70, 63, 105, 66, 107, 300, 293, 334, 296, 336):
            down[idx, 1] = 175.0  # 25 px above eye center
        expr = self.mapper.map(down)
        self.assertGreater(expr["BrowLowererLeft"], 0.95)
        self.assertGreater(expr["BrowLowererRight"], 0.95)
        self.assertAlmostEqual(expr["BrowInnerUpLeft"], 0.0, places=4)

    def test_head_yaw(self) -> None:
        self.assertAlmostEqual(estimate_head_yaw(self.neutral_pts), 0.0, places=3)
        pts = self.neutral_pts.copy()
        pts[1, 0] = 290.0  # nose 50 px right of eye midpoint (240); interocular 80
        yaw = estimate_head_yaw(pts)
        self.assertGreater(yaw, 30.0)
        self.assertLess(yaw, 65.0)
        self.assertAlmostEqual(estimate_head_yaw(pts, mirror=True), -yaw, places=4)

    def test_invalid_landmarks(self) -> None:
        with self.assertRaises(ValueError):
            raw_metrics(np.zeros((10, 2), dtype=np.float32))

    def test_default_neutral_keys_present(self) -> None:
        mapper = ExpressionMapper()
        self.assertEqual(mapper.neutral.keys(), DEFAULT_NEUTRAL.keys())


if __name__ == "__main__":
    unittest.main()