"""CLI: camera -> XDNA1 pose + CPU face mesh -> VRChat OSC (trackers + face blob).

Examples
--------
Offline image smoke test::

    python -m xdna1_mocap --image bus.jpg \\
        --pose-model yolov8n-pose_cut_xint8.onnx --pose-provider npu \\
        --xclbin 4x4_genuine.xclbin --cache-dir cache_pose --out preview.jpg

Live webcam to VRChat (127.0.0.1:9000)::

    python -m xdna1_mocap --camera 0 \\
        --pose-model yolov8n-pose_cut_xint8.onnx --pose-provider npu \\
        --xclbin 4x4_genuine.xclbin --cache-dir cache_pose \\
        --face-model face_landmark_barracuda.onnx --face-provider cpu \\
        --face-calib 30 --out preview.jpg
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from vrc_osc import OscClient, TRACKER_ROLES

from .pipeline import FrameResult, MocapPipeline, PipelineConfig, annotate_frame


def _parse_center(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("--face-center must be 'cx,cy'")
    return float(parts[0]), float(parts[1])


def _with_cpu_fallback(name: str, requested: str, make_npu, make_cpu):
    """Build a component NPU-first and fall back to CPU when NPU cannot run.

    ``requested`` may be ``"cpu"``, ``"npu"`` or ``"auto"``.  Both ``"npu"``
    and ``"auto"`` try the NPU factory first; any exception (missing xclbin,
    VitisAI EP unavailable, compile/runtime failure) triggers the CPU factory
    and returns a human-readable ``fallback_reason``.
    """
    if requested == "cpu":
        return make_cpu(), None
    try:
        return make_npu(), None
    except Exception as exc:  # pragma: no cover - exercised with mocks in tests
        reason = f"{type(exc).__name__}: {exc}"
        print(
            f"[xdna1-mocap] {name}: NPU unavailable ({reason}); falling back to CPU",
            file=sys.stderr,
        )
        return make_cpu(), reason


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="xdna1_mocap",
        description="XDNA1 NPU pose + CPU face mesh -> VRChat OSC trackers and face blob",
    )
    p.add_argument("--pose-model", help="head-cut XINT8 YOLOv8n-pose ONNX")
    p.add_argument("--pose-provider", choices=["npu", "cpu", "auto"], default="npu", help="npu/auto try NPU first and fall back to CPU when unavailable")
    p.add_argument("--xclbin", help="Phoenix 4x4 xclbin (NPU only)")
    p.add_argument("--cache-dir", help="VitisAI compilation cache dir (NPU only)")
    p.add_argument("--pose-cache-key", default="xdna1_pose_v1")
    p.add_argument("--pose-conf", type=float, default=0.35)
    p.add_argument("--no-pose", action="store_true")

    p.add_argument("--face-model", help="MediaPipe face_landmark ONNX (FP32 recommended)")
    p.add_argument("--face-provider", choices=["cpu", "npu", "auto"], default="cpu", help="auto uses NPU only for *preluconv*.onnx models, else CPU")
    p.add_argument("--face-cache-dir", default=None)
    p.add_argument("--face-side", type=float, default=None, help="override square crop side (px)")
    p.add_argument("--face-center", default=None, help="override crop center 'cx,cy' (px)")
    p.add_argument("--face-presence-min", type=float, default=10.0)
    p.add_argument("--face-calib", type=int, default=0, help="neutral calibration frames (e.g. 30)")
    p.add_argument("--yaw-offset", type=float, default=0.0, help="manual head yaw offset in degrees")
    p.add_argument("--body-calib", type=int, default=0, help="full-body calibration window in frames (e.g. 60 ≈ 2s; 0 = per-frame bbox scale)")
    p.add_argument("--pose3d-model", help="InstantHMR MHR70 ONNX; enables 3D trackers (positions + rotations)")
    p.add_argument("--pose3d-provider", choices=["cpu", "npu", "auto"], default="cpu", help="InstantHMR NPU is unavailable; npu/auto fall back to CPU FP32")
    p.add_argument("--pose3d-xclbin", help="Phoenix 4x4 xclbin for 3D NPU (defaults to --xclbin)")
    p.add_argument("--pose3d-cache-dir", help="VitisAI cache dir for 3D model")
    p.add_argument("--pose3d-cache-key", default="xdna1_instanthmr_v1")
    p.add_argument("--no-face", action="store_true")

    p.add_argument("--no-trackers", action="store_true", help="do not send OSC trackers")
    p.add_argument("--no-face-blob", action="store_true", help="do not send /tracking/face/v1")
    p.add_argument("--user-height", type=float, default=1.75, help="metres, for full-body scale")
    p.add_argument("--mirror", action="store_true", help="flip left/right interpretation")
    p.add_argument("--smooth", type=float, default=0.5, help="EMA alpha (1=off)")

    p.add_argument("--osc-host", default="127.0.0.1")
    p.add_argument("--osc-port", type=int, default=9000)
    p.add_argument("--dry-run", action="store_true", help="compute and print without creating UDP socket")

    p.add_argument("--image", help="run one offline image instead of the camera")
    p.add_argument("--video", help="process an offline video file (e.g. webm/mp4) instead of the camera")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--frames", type=int, default=0, help="stop after N frames (0=until duration/Ctrl+C; video 0=all)")
    p.add_argument("--duration", type=float, default=0.0, help="stop after N wall seconds (0=until frames/Ctrl+C)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument(
        "--overlap-npu",
        action="store_true",
        help="run next frame's NPU pose/face on a worker thread while CPU 3D runs on the current frame",
    )
    p.add_argument("--out", help="write annotated preview image here")
    p.add_argument("--out-video", help="write an annotated video here (video/camera mode, mp4v)")
    return p


def _median_dict(samples: list[dict[str, float]]) -> dict[str, float]:
    if not samples:
        return {}
    keys = sorted({k for row in samples for k in row})
    out = {}
    for k in keys:
        vals = [row[k] for row in samples if k in row]
        out[k] = round(float(statistics.median(vals)), 3)
    return out


def _tracker_stats(
    results: list[FrameResult],
) -> tuple[dict[str, int], dict[str, dict[str, list[float]]], dict[str, dict[str, list[float]]]]:
    coverage: dict[str, int] = {}
    ranges: dict[str, dict[str, list[float]]] = {}
    rot_ranges: dict[str, dict[str, list[float]]] = {}
    for r in results:
        sol = r.tracker_solution
        if sol is None:
            continue
        for tid, pose in sol.poses.items():
            key = f"{tid}:{TRACKER_ROLES.get(tid, tid)}"
            coverage[key] = coverage.get(key, 0) + 1
            rng = ranges.setdefault(key, {"x": [1e9, -1e9], "y": [1e9, -1e9], "z": [1e9, -1e9]})
            for axis, val in zip(("x", "y", "z"), pose.position):
                rng[axis][0] = min(rng[axis][0], float(val))
                rng[axis][1] = max(rng[axis][1], float(val))
            rrng = rot_ranges.setdefault(key, {"rx": [1e9, -1e9], "ry": [1e9, -1e9], "rz": [1e9, -1e9]})
            for axis, val in zip(("rx", "ry", "rz"), pose.rotation):
                rrng[axis][0] = min(rrng[axis][0], float(val))
                rrng[axis][1] = max(rrng[axis][1], float(val))
        if sol.head is not None:
            coverage["head_rotation"] = coverage.get("head_rotation", 0) + 1
            if sol.head_has_position:
                coverage["head_position"] = coverage.get("head_position", 0) + 1
    rounded = {
        key: {axis: [round(v[0], 4), round(v[1], 4)] for axis, v in rng.items()}
        for key, rng in ranges.items()
    }
    rounded_rot = {
        key: {axis: [round(v[0], 2), round(v[1], 2)] for axis, v in rng.items()}
        for key, rng in rot_ranges.items()
    }
    return coverage, rounded, rounded_rot


def _summarize(
    results: list[FrameResult],
    *,
    elapsed_s: float,
    camera_info: dict,
    pose_info: dict,
    face_info: dict,
    osc_info: dict,
    preview_path: str | None,
    pose3d_info: dict | None = None,
) -> dict:
    n = len(results)
    mode_counts: dict[str, int] = {}
    pose_scores: list[float] = []
    face_present = 0
    face_presences: list[float] = []
    last_expr: dict[str, float] = {}
    calib_progress = (0, 0)
    body_progress = (0, 0)
    body_geometry = None
    for r in results:
        if r.tracker_solution is not None:
            mode = r.tracker_solution.mode
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        pose_scores.append(r.pose_score)
        if r.face_result is not None:
            face_presences.append(float(r.face_result.presence))
            if r.expressions is not None:
                face_present += 1
                last_expr = r.expressions
        if r.calibrating:
            calib_progress = r.calibration_progress
        if r.body_calibrating:
            body_progress = r.body_calibration_progress
        if r.body_geometry is not None:
            body_geometry = r.body_geometry
    last = results[-1] if results else None
    tracker_coverage, tracker_ranges, tracker_rotation_ranges = _tracker_stats(results)
    summary = {
        "frames": n,
        "elapsed_s": round(elapsed_s, 3),
        "fps": round(n / max(elapsed_s, 1e-9), 2),
        "camera": camera_info,
        "pose": pose_info,
        "pose3d": pose3d_info or {"enabled": False},
        "face": face_info,
        "osc": osc_info,
        "tracker_modes": mode_counts,
        "tracker_coverage": tracker_coverage,
        "tracker_position_ranges": tracker_ranges,
        "tracker_rotation_ranges": tracker_rotation_ranges,
        "pose_score_mean": round(float(np.mean(pose_scores)), 4) if pose_scores else None,
        "pose_detect_ratio": round(sum(1 for s in pose_scores if s > 0) / n, 4) if n else None,
        "face_detect_ratio": round(face_present / n, 4) if n else None,
        "face_presence_mean": round(float(np.mean(face_presences)), 3) if face_presences else None,
        "timings_ms_median": _median_dict([r.timings_ms for r in results]),
        "last_expressions": last_expr,
        "calibration_progress": list(calib_progress),
        "body_calibration_progress": list(body_progress),
        "body_geometry": body_geometry,
        "last_tracker": last.tracker_solution.to_dict() if last and last.tracker_solution else None,
        "preview": preview_path,
    }
    return summary


def _make_pipeline(
    args: argparse.Namespace, osc: OscClient | None, pose, face, pose3d=None
) -> MocapPipeline:
    cfg = PipelineConfig(
        enable_trackers=not args.no_trackers,
        enable_face_blob=not args.no_face_blob,
        user_height_m=args.user_height,
        mirror=args.mirror,
        face_center_override=_parse_center(args.face_center),
        face_side_override=args.face_side,
        face_presence_min=args.face_presence_min,
        face_calib_frames=args.face_calib,
        yaw_offset_deg=args.yaw_offset,
        smooth_alpha=args.smooth,
        body_calib_frames=args.body_calib,
    )
    return MocapPipeline(
        pose_estimator=pose, face_estimator=face, osc=osc, config=cfg, pose3d=pose3d
    )


def _run_capture(
    cap: cv2.VideoCapture,
    args: argparse.Namespace,
    pipeline: MocapPipeline,
    source_info: dict,
    *,
    is_camera: bool,
) -> tuple[list[FrameResult], float, str | None, str | None]:
    """Process frames from an opened cv2 capture; shared by camera and video modes."""
    results: list[FrameResult] = []
    last_frame: np.ndarray | None = None
    writer: cv2.VideoWriter | None = None
    out_video_path: str | None = None
    if args.out_video:
        outv = Path(args.out_video)
        outv.parent.mkdir(parents=True, exist_ok=True)
        fps_out = float(source_info.get("reported_fps") or 30.0)
        if not (0.5 <= fps_out <= 240.0):
            fps_out = 30.0
        width = int(source_info.get("width") or 0)
        height = int(source_info.get("height") or 0)
        if width > 0 and height > 0:
            writer = cv2.VideoWriter(str(outv), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (width, height))
            if writer.isOpened():
                out_video_path = str(outv.resolve())
            else:
                print(f"warning: cannot open --out-video {outv}", file=sys.stderr)
                writer = None

    t_start = time.perf_counter()
    fails = 0

    def _record(frame: np.ndarray, res: FrameResult) -> None:
        nonlocal last_frame
        results.append(res)
        last_frame = frame
        if writer is not None:
            ann_frame = annotate_frame(frame, res)
            if ann_frame.shape[1] != width or ann_frame.shape[0] != height:
                ann_frame = cv2.resize(ann_frame, (width, height))
            writer.write(ann_frame)
        if len(results) % 100 == 0:
            print(
                f"frame={len(results)} mode={res.tracker_solution.mode if res.tracker_solution else 'none'} "
                f"total_ms={res.timings_ms.get('total', 0):.1f}",
                file=sys.stderr,
            )

    if args.overlap_npu:
        # Two-stage pipeline: worker thread runs next frame's NPU front-end
        # (pose + face detect) while the main thread runs current frame's CPU
        # 3D model/solver/OSC.  Frames stay ordered one-to-one.
        executor = ThreadPoolExecutor(max_workers=1)
        frames_read = 0

        def _read_next() -> np.ndarray | None:
            nonlocal fails, frames_read
            while True:
                if args.frames and frames_read >= args.frames:
                    return None
                if args.duration and (time.perf_counter() - t_start) >= args.duration:
                    return None
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_camera:
                        fails += 1
                        if fails > 10:
                            print("error: camera read failed repeatedly", file=sys.stderr)
                            return None
                        continue
                    return None
                fails = 0
                frames_read += 1
                return frame

        try:
            cur_frame = _read_next()
            future = executor.submit(pipeline.observe_frame, cur_frame) if cur_frame is not None else None
            while cur_frame is not None:
                assert future is not None
                obs = future.result()
                next_frame = _read_next()
                future = executor.submit(pipeline.observe_frame, next_frame) if next_frame is not None else None
                res = pipeline.process_frame(cur_frame, observation=obs)
                _record(cur_frame, res)
                cur_frame = next_frame
        except KeyboardInterrupt:
            pass
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            elapsed = time.perf_counter() - t_start
            cap.release()
            if writer is not None:
                writer.release()
    else:
        try:
            while True:
                if args.frames and len(results) >= args.frames:
                    break
                if args.duration and (time.perf_counter() - t_start) >= args.duration:
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_camera:
                        fails += 1
                        if fails > 10:
                            print("error: camera read failed repeatedly", file=sys.stderr)
                            break
                        continue
                    break  # end of video file
                fails = 0
                res = pipeline.process_frame(frame)
                _record(frame, res)
        except KeyboardInterrupt:
            pass
        finally:
            elapsed = time.perf_counter() - t_start
            cap.release()
            if writer is not None:
                writer.release()

    preview_path = None
    if args.out and last_frame is not None:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        ann = annotate_frame(last_frame, results[-1], extra_text=f"fps={len(results) / max(elapsed, 1e-9):.1f}")
        cv2.imwrite(str(out), ann)
        preview_path = str(out.resolve())
    return results, elapsed, preview_path, out_video_path


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.image and args.video:
        parser.error("--image and --video are mutually exclusive")

    pose = None
    face = None
    pose3d = None
    pose_info: dict = {"enabled": False}
    face_info: dict = {"enabled": False}
    pose3d_info: dict = {"enabled": False}
    if args.pose3d_model and not args.no_pose:
        from .pose3d import InstantHMR

        t0 = time.perf_counter()
        pose3d_fallback = None
        pose3d_provider = "cpu"
        if args.pose3d_provider in ("npu", "auto"):
            pose3d_fallback = (
                "InstantHMR has no validated NPU path: FP16/FP32 fall back to CPU and "
                "XINT8 degrades joints_cam MAE to ~0.93 m; using CPU FP32"
            )
        pose3d = InstantHMR(
            args.pose3d_model,
            provider=pose3d_provider,
            xclbin=args.pose3d_xclbin or args.xclbin,
            cache_dir=args.pose3d_cache_dir or args.cache_dir,
            cache_key=args.pose3d_cache_key,
        )
        pose3d_info = {
            "enabled": True,
            "model": str(Path(args.pose3d_model)),
            "requested_provider": args.pose3d_provider,
            "provider": pose3d_provider,
            "fallback_reason": pose3d_fallback,
            "load_s": round(time.perf_counter() - t0, 3),
        }

    if args.pose_model and not args.no_pose:
        from xdna1_pose import PoseEstimator

        t0 = time.perf_counter()

        def _make_pose(prov: str):
            est = PoseEstimator(
                args.pose_model,
                provider=prov,
                xclbin=args.xclbin,
                cache_dir=args.cache_dir,
                cache_key=args.pose_cache_key,
                conf_thres=args.pose_conf,
            )
            return est, est.warmup(2)

        pose, pose_fallback = _with_cpu_fallback(
            "pose",
            args.pose_provider,
            lambda: _make_pose("npu"),
            lambda: _make_pose("cpu"),
        )
        pose, warm = pose
        pose_info = {
            "enabled": True,
            "model": str(Path(args.pose_model)),
            "requested_provider": args.pose_provider,
            "provider": pose.provider,
            "fallback_reason": pose_fallback,
            "load_s": round(time.perf_counter() - t0, 3),
            "warmup_ms": round(warm, 3),
        }
    if args.face_model and not args.no_face:
        from facemesh_xint8 import FaceMesh

        t0 = time.perf_counter()
        face_name = Path(args.face_model).name.lower()
        face_npu_compatible = "preluconv" in face_name
        face_cache_key = "facemesh_preluconv_v1" if face_npu_compatible else "facemesh_xint8_v1"

        def _make_face(prov: str):
            est = FaceMesh(
                args.face_model,
                provider=prov,
                xclbin=args.xclbin,
                cache_dir=args.face_cache_dir or args.cache_dir,
                cache_key=face_cache_key,
            )
            return est, est.warmup(2)

        face_fallback = None
        if args.face_provider == "cpu":
            face, warm = _make_face("cpu")
        elif not face_npu_compatible:
            face_fallback = (
                "face model is not NPU-compatible (PReLU graph); use a "
                "*preluconv*.onnx model for NPU, falling back to CPU"
            )
            if args.face_provider == "npu":
                print(f"[xdna1-mocap] face: {face_fallback}", file=sys.stderr)
            face, warm = _make_face("cpu")
        else:
            face, face_fallback = _with_cpu_fallback(
                "face",
                "npu",
                lambda: _make_face("npu"),
                lambda: _make_face("cpu"),
            )
            face, warm = face
        face_info = {
            "enabled": True,
            "model": str(Path(args.face_model)),
            "requested_provider": args.face_provider,
            "provider": face.provider,
            "fallback_reason": face_fallback,
            "load_s": round(time.perf_counter() - t0, 3),
            "warmup_ms": round(warm, 3),
        }
    if pose is None and face is None:
        parser.error("at least one of --pose-model / --face-model is required (without --no-*)")

    osc: OscClient | None = None
    if not args.dry_run:
        osc = OscClient(args.osc_host, args.osc_port)
    pipeline = _make_pipeline(args, osc, pose, face, pose3d)

    # ---------------- offline image mode ----------------
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"error: cannot read image {args.image}", file=sys.stderr)
            return 2
        t0 = time.perf_counter()
        result = pipeline.process_frame(img)
        elapsed = time.perf_counter() - t0
        preview_path = None
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            ann = annotate_frame(img, result, extra_text=f"{img.shape[1]}x{img.shape[0]}")
            cv2.imwrite(str(out), ann)
            preview_path = str(out.resolve())
        summary = _summarize(
            [result],
            elapsed_s=elapsed,
            camera_info={"mode": "image", "path": str(Path(args.image))},
            pose_info=pose_info,
            face_info=face_info,
            osc_info={
                "dry_run": args.dry_run,
                "host": args.osc_host,
                "port": args.osc_port,
                "sent_messages": result.sent_messages,
            },
            preview_path=preview_path,
            pose3d_info=pose3d_info,
        )
        summary["image_shape"] = list(img.shape)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if osc is not None:
            osc.close()
        return 0

    # ---------------- offline video mode ----------------
    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"error: cannot open video {args.video}", file=sys.stderr)
            return 2
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS))
        vid_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_info = {
            "mode": "video",
            "path": str(Path(args.video)),
            "width": vid_w,
            "height": vid_h,
            "reported_fps": vid_fps,
            "reported_frames": vid_n,
            "duration_s": round(vid_n / vid_fps, 3) if vid_fps > 0 else None,
        }
        results, elapsed, preview_path, out_video_path = _run_capture(
            cap, args, pipeline, video_info, is_camera=False
        )
        summary = _summarize(
            results,
            elapsed_s=elapsed,
            camera_info=video_info,
            pose_info=pose_info,
            face_info=face_info,
            osc_info={
                "dry_run": args.dry_run,
                "host": args.osc_host,
                "port": args.osc_port,
                "sent_messages": sum(r.sent_messages for r in results),
            },
            preview_path=preview_path,
            pose3d_info=pose3d_info,
        )
        summary["video_output"] = out_video_path
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if osc is not None:
            osc.close()
        return 0

    # ---------------- camera mode ----------------
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"error: cannot open camera {args.camera}", file=sys.stderr)
        return 2
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)
    for _ in range(max(0, args.warmup)):
        cap.read()
    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cam_fps = float(cap.get(cv2.CAP_PROP_FPS))
    camera_info = {"mode": "camera", "index": args.camera, "width": cam_w, "height": cam_h, "reported_fps": cam_fps}

    results, elapsed, preview_path, out_video_path = _run_capture(
        cap, args, pipeline, camera_info, is_camera=True
    )
    summary = _summarize(
        results,
        elapsed_s=elapsed,
        camera_info=camera_info,
        pose_info=pose_info,
        face_info=face_info,
        osc_info={
            "dry_run": args.dry_run,
            "host": args.osc_host,
            "port": args.osc_port,
            "sent_messages": sum(r.sent_messages for r in results),
        },
        preview_path=preview_path,
        pose3d_info=pose3d_info,
    )
    if out_video_path:
        summary["video_output"] = out_video_path
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if osc is not None:
        osc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())