"""Unit tests for MocapPipeline orchestration and OSC loopback."""
from __future__ import annotations

import socket
import unittest
from types import SimpleNamespace

import numpy as np

from vrc_osc import OscClient, decode_face_payload, decode_message
from xdna1_mocap.expressions import ExpressionMapper, raw_metrics
from xdna1_mocap.pipeline import MocapPipeline, PipelineConfig

try:
    from .test_expressions import make_face
    from .test_trackers import make_detection
except ImportError:  # unittest discover -s tests
    from test_expressions import make_face
    from test_trackers import make_detection


class FakePose:
    def __init__(self, detections):
        self.detections = detections
        self.calls = 0

    def predict(self, frame):
        self.calls += 1
        return list(self.detections)


class FakeFace:
    def __init__(self, points, presence=25.0):
        self.points = points
        self.presence = presence
        self.calls = []

    def detect(self, frame, bbox=None, center=None, side=None, expand=1.4):
        self.calls.append({"center": center, "side": side, "bbox": bbox})
        crop = SimpleNamespace(x0=0.0, y0=0.0, side=float(side or 0.0))
        return SimpleNamespace(presence=self.presence, points_frame=self.points, crop=crop)


class FakeOsc:
    def __init__(self):
        self.calls = []

    def send(self, address, *args):
        self.calls.append((address, args))
        return 0

    def send_face(self, values=None):
        self.calls.append(("/tracking/face/v1", dict(values or {})))
        return 0


FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.det = make_detection()
        self.pts = make_face()

    def test_full_pipeline_sends_trackers_and_face(self) -> None:
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=FakeFace(self.pts, 25.0),
            osc=osc,
            config=PipelineConfig(face_calib_frames=0, smooth_alpha=1.0),
        )
        res = pipe.process_frame(FRAME)
        self.assertEqual(res.tracker_solution.mode, "full_body")
        self.assertGreaterEqual(res.tracker_solution.head.rotation[1], -0.01)
        self.assertLessEqual(res.tracker_solution.head.rotation[1], 0.01)
        self.assertIsNotNone(res.expressions)
        self.assertEqual(res.face_payload_len, 102)
        self.assertEqual(res.sent_messages, 7 * 2 + 2 + 1)  # 7 body trackers + head + face
        addresses = [a for a, _ in osc.calls]
        self.assertIn("/tracking/trackers/1/position", addresses)
        self.assertIn("/tracking/trackers/head/rotation", addresses)
        self.assertEqual(addresses.count("/tracking/face/v1"), 1)
        self.assertIn("JawOpen", res.expressions)
        # Auto face crop should be a square inside the 1280x720 frame.
        self.assertEqual(len(res.face_center_side), 3)
        self.assertGreater(res.face_center_side[2], 100)
        self.assertLessEqual(res.face_center_side[2], 720)

    def test_no_trackers_flag(self) -> None:
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=FakeFace(self.pts, 25.0),
            osc=osc,
            config=PipelineConfig(enable_trackers=False, smooth_alpha=1.0),
        )
        res = pipe.process_frame(FRAME)
        self.assertEqual(res.sent_messages, 1)
        self.assertEqual([a for a, _ in osc.calls], ["/tracking/face/v1"])

    def test_face_lost_sends_neutral_once(self) -> None:
        osc = FakeOsc()
        face = FakeFace(self.pts, 25.0)
        pipe = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=face,
            osc=osc,
            config=PipelineConfig(smooth_alpha=1.0),
        )
        pipe.process_frame(FRAME)  # face present
        face.presence = 2.0  # below threshold
        r2 = pipe.process_frame(FRAME)
        face.presence = 2.0
        r3 = pipe.process_frame(FRAME)
        face_msgs = [c for c in osc.calls if c[0] == "/tracking/face/v1"]
        self.assertEqual(len(face_msgs), 2)  # active + one neutral reset
        self.assertEqual(face_msgs[-1][1], {})
        self.assertEqual(r2.sent_messages, 7 * 2 + 2 + 1)
        self.assertEqual(r3.sent_messages, 7 * 2 + 2)

    def test_calibration_frames_gate_face_blob(self) -> None:
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=FakeFace(self.pts, 25.0),
            osc=osc,
            config=PipelineConfig(face_calib_frames=2, smooth_alpha=1.0),
        )
        r1 = pipe.process_frame(FRAME)
        self.assertTrue(r1.calibrating)
        self.assertEqual(r1.calibration_progress, (1, 2))
        self.assertIsNone(r1.expressions)
        self.assertEqual([c for c in osc.calls if c[0] == "/tracking/face/v1"], [])

        r2 = pipe.process_frame(FRAME)
        self.assertTrue(r2.calibrating)
        self.assertEqual(r2.calibration_progress, (2, 2))
        self.assertIsNone(r2.expressions)
        self.assertEqual(len([c for c in osc.calls if c[0] == "/tracking/face/v1"]), 0)
        self.assertTrue(pipe.mapper.calibrated)

        r3 = pipe.process_frame(FRAME)
        self.assertIsNotNone(r3.expressions)
        self.assertEqual(len([c for c in osc.calls if c[0] == "/tracking/face/v1"]), 1)
        expr = r3.expressions
        self.assertAlmostEqual(expr["EyeClosedLeft"], 0.0, places=3)
        self.assertAlmostEqual(expr["JawOpen"], 0.0, places=3)
        self.assertAlmostEqual(expr["MouthClosed"], 1.0, places=3)

    def test_face_only_sends_head_yaw_and_face(self) -> None:
        osc = FakeOsc()
        pts = self.pts.copy()
        pts[1, 0] = 290.0  # nose right -> yaw about +50 deg
        pipe = MocapPipeline(
            pose_estimator=None,
            face_estimator=FakeFace(pts, 25.0),
            osc=osc,
            config=PipelineConfig(smooth_alpha=1.0),
        )
        res = pipe.process_frame(FRAME)
        self.assertEqual(res.tracker_solution.mode, "head_only")
        self.assertFalse(res.tracker_solution.head_has_position)
        self.assertGreater(res.tracker_solution.head.rotation[1], 30.0)
        addresses = [a for a, _ in osc.calls]
        self.assertEqual(addresses, ["/tracking/trackers/head/rotation", "/tracking/face/v1"])
        self.assertEqual(res.sent_messages, 2)

    def test_no_detection_resets_once(self) -> None:
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=FakePose([]),
            face_estimator=FakeFace(self.pts, 0.0),
            osc=osc,
            config=PipelineConfig(smooth_alpha=1.0),
        )
        r1 = pipe.process_frame(FRAME)
        r2 = pipe.process_frame(FRAME)
        self.assertEqual(r1.tracker_solution.mode, "none")
        self.assertEqual(r1.sent_messages, 1)  # neutral face blob once
        self.assertEqual(r2.sent_messages, 0)

    def test_body_calibration_gates_body_trackers(self) -> None:
        osc = FakeOsc()
        pipe = MocapPipeline(
            pose_estimator=FakePose([self.det]),
            face_estimator=None,
            osc=osc,
            config=PipelineConfig(body_calib_frames=2, smooth_alpha=1.0),
        )
        r1 = pipe.process_frame(FRAME)
        self.assertTrue(r1.body_calibrating)
        self.assertEqual(r1.body_calibration_progress, (1, 2))
        self.assertEqual(r1.tracker_solution.mode, "calibrating")
        self.assertFalse(any(a.endswith("/position") for a, _ in osc.calls))

        r2 = pipe.process_frame(FRAME)
        self.assertTrue(r2.body_calibrating)
        self.assertEqual(r2.body_calibration_progress, (2, 2))
        self.assertIsNotNone(r2.body_geometry)
        self.assertFalse(any(a.endswith("/position") for a, _ in osc.calls))

        osc.calls.clear()
        r3 = pipe.process_frame(FRAME)
        self.assertFalse(r3.body_calibrating)
        self.assertEqual(r3.tracker_solution.mode, "full_body")
        expected_mpp = (1.75 * 0.2857) / 180.0
        self.assertAlmostEqual(r3.tracker_solution.meters_per_pixel, expected_mpp, places=6)
        self.assertEqual(r3.sent_messages, 7 * 2 + 2)

    def test_smoothing(self) -> None:
        pipe = MocapPipeline(
            osc=None,
            config=PipelineConfig(smooth_alpha=0.5),
        )
        sm = pipe._smooth_expressions({"JawOpen": 1.0})
        self.assertAlmostEqual(sm["JawOpen"], 1.0, places=4)  # first frame passes through
        sm = pipe._smooth_expressions({"JawOpen": 0.0})
        self.assertAlmostEqual(sm["JawOpen"], 0.5, places=4)
        sm = pipe._smooth_expressions({"JawOpen": 0.0})
        self.assertAlmostEqual(sm["JawOpen"], 0.25, places=4)
        self.assertAlmostEqual(pipe._smooth_yaw(20.0), 20.0, places=4)
        self.assertAlmostEqual(pipe._smooth_yaw(40.0), 30.0, places=4)

    def test_real_udp_loopback(self) -> None:
        rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx.bind(("127.0.0.1", 0))
        rx.settimeout(0.25)
        port = rx.getsockname()[1]
        try:
            with OscClient("127.0.0.1", port) as osc:
                mapper = ExpressionMapper()
                mapper.calibrate_from_samples([raw_metrics(self.pts)])
                pipe = MocapPipeline(
                    pose_estimator=FakePose([self.det]),
                    face_estimator=FakeFace(self.pts, 25.0),
                    osc=osc,
                    config=PipelineConfig(smooth_alpha=1.0),
                    mapper=mapper,
                )
                res = pipe.process_frame(FRAME)
                self.assertGreater(res.sent_messages, 10)
            received = []
            while True:
                try:
                    data, _ = rx.recvfrom(65535)
                except socket.timeout:
                    break
                received.append(decode_message(data))
        finally:
            rx.close()

        addresses = [a for a, _ in received]
        self.assertEqual(len(received), res.sent_messages)
        self.assertIn("/tracking/trackers/1/position", addresses)
        self.assertIn("/tracking/trackers/head/rotation", addresses)
        face_packets = [args for addr, args in received if addr == "/tracking/face/v1"]
        self.assertEqual(len(face_packets), 1)
        blob = face_packets[0][0]
        self.assertEqual(len(blob), 102)
        decoded = decode_face_payload(blob)
        self.assertEqual(decoded["MouthClosed"], 1.0)  # neutral synthetic face
        pos = [args for addr, args in received if addr == "/tracking/trackers/1/position"][0]
        self.assertEqual(len(pos), 3)
        self.assertAlmostEqual(pos[0], 0.0, places=4)


if __name__ == "__main__":
    unittest.main()