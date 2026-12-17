"""Tests for the two-stage NPU/CPU overlapped observation path."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from xdna1_mocap.pipeline import MocapPipeline, PipelineConfig

try:
    from .test_pipeline import FakeFace, FakeOsc, FakePose, FRAME
    from .test_expressions import make_face
    from .test_trackers import make_detection
except ImportError:  # unittest discover -s tests
    from test_pipeline import FakeFace, FakeOsc, FakePose, FRAME
    from test_expressions import make_face
    from test_trackers import make_detection


class OverlapObservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.det = make_detection()
        self.pts = make_face()

    def test_process_frame_with_observation_does_not_call_frontend_again(self) -> None:
        pose = FakePose([self.det])
        face = FakeFace(self.pts, 25.0)
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=pose,
            face_estimator=face,
            osc=osc,
            config=PipelineConfig(face_calib_frames=0, smooth_alpha=1.0),
        )
        obs = pipe.observe_frame(FRAME)
        self.assertEqual(pose.calls, 1)
        self.assertEqual(len(face.calls), 1)
        res = pipe.process_frame(FRAME, observation=obs)
        self.assertEqual(pose.calls, 1)
        self.assertEqual(len(face.calls), 1)
        self.assertEqual(res.detection, self.det)
        self.assertIsNotNone(res.face_result)
        self.assertEqual(res.tracker_solution.mode, "full_body")
        self.assertIsNotNone(res.expressions)
        self.assertEqual(res.face_payload_len, 102)
        self.assertIn("pose", res.timings_ms)
        self.assertIn("face", res.timings_ms)
        self.assertIn("total", res.timings_ms)

    def test_observation_matches_serial_result(self) -> None:
        pipe_serial = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=FakeFace(self.pts, 25.0),
            osc=FakeOsc(),
            config=PipelineConfig(face_calib_frames=0, smooth_alpha=1.0),
        )
        pipe_overlap = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=FakeFace(self.pts, 25.0),
            osc=FakeOsc(),
            config=PipelineConfig(face_calib_frames=0, smooth_alpha=1.0),
        )
        a = pipe_serial.process_frame(FRAME)
        obs = pipe_overlap.observe_frame(FRAME)
        b = pipe_overlap.process_frame(FRAME, observation=obs)
        self.assertEqual(a.tracker_solution.mode, b.tracker_solution.mode)
        self.assertEqual(a.expressions.keys(), b.expressions.keys())
        for k in a.expressions:
            self.assertAlmostEqual(a.expressions[k], b.expressions[k], places=6)
        self.assertEqual(a.sent_messages, b.sent_messages)


if __name__ == "__main__":
    unittest.main()