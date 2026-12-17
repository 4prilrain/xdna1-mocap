import unittest

from xdna1_mocap.__main__ import _with_cpu_fallback


class CpuFallbackTests(unittest.TestCase):
    def test_cpu_request_never_calls_npu(self):
        calls = []
        value, reason = _with_cpu_fallback(
            "pose",
            "cpu",
            lambda: calls.append("npu"),
            lambda: calls.append("cpu") or "cpu-est",
        )
        self.assertEqual(value, "cpu-est")
        self.assertIsNone(reason)
        self.assertEqual(calls, ["cpu"])

    def test_npu_success_has_no_fallback(self):
        value, reason = _with_cpu_fallback(
            "pose", "npu", lambda: "npu-est", lambda: "cpu-est"
        )
        self.assertEqual(value, "npu-est")
        self.assertIsNone(reason)

    def test_auto_falls_back_to_cpu_on_exception(self):
        def fail():
            raise RuntimeError("VitisAIExecutionProvider is not active")

        value, reason = _with_cpu_fallback("pose", "auto", fail, lambda: "cpu-est")
        self.assertEqual(value, "cpu-est")
        self.assertIsNotNone(reason)
        self.assertIn("VitisAIExecutionProvider", reason)

    def test_explicit_npu_also_falls_back(self):
        def fail():
            raise FileNotFoundError("xclbin")

        value, reason = _with_cpu_fallback("face", "npu", fail, lambda: "cpu-est")
        self.assertEqual(value, "cpu-est")
        self.assertIn("FileNotFoundError", reason)


if __name__ == "__main__":
    unittest.main()