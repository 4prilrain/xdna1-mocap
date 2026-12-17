"""XDNA1 mocap: model-agnostic tracker solver + VRChat OSC closed loop.

Public API:
    PipelineConfig, FrameResult, MocapPipeline, annotate_frame
    TrackerCalibration, TrackerSolution, solve_trackers, estimate_yaw_from_coco
    ExpressionMapper, raw_metrics, estimate_head_yaw
"""

from .expressions import ExpressionMapper, estimate_head_yaw, raw_metrics
from .pose3d import InstantHMR, Pose3DSolver, Pose3DSolverConfig, preprocess_instanthmr
from .trackers import (
    BodyCalibrator,
    BodyGeometry,
    TrackerCalibration,
    TrackerSolution,
    estimate_yaw_from_coco,
    solve_trackers,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ExpressionMapper",
    "estimate_head_yaw",
    "raw_metrics",
    "InstantHMR",
    "Pose3DSolver",
    "Pose3DSolverConfig",
    "preprocess_instanthmr",
    "BodyCalibrator",
    "BodyGeometry",
    "TrackerCalibration",
    "TrackerSolution",
    "estimate_yaw_from_coco",
    "solve_trackers",
    "PipelineConfig",
    "FrameResult",
    "MocapPipeline",
    "annotate_frame",
]


def __getattr__(name: str):
    # Keep pipeline imports lazy so expressions/trackers can be tested without opencv.
    if name in ("PipelineConfig", "FrameResult", "MocapPipeline", "annotate_frame"):
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")