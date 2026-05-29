"""
File: record_dataset.py
Author: Raphael Schmidt
Date: 2026-03-11
────────────────────────────────────────────────────────────────────────────────
Record and save color + depth frames + robot TCP pose from the RealSense D435.

Saves to a timestamped session folder::

    data/<timestamp>/
    ├── color/   *.png  (BGR, lossless)
    ├── depth/   *.npy  (uint16, mm)
    ├── poses/   *.npy  (4x4 float64 homogeneous transform, or None)
    └── meta.json       (intrinsics K + dist)

Usage (with robot)::

    python record_dataset.py

Usage (without robot / camera only)::

    python record_dataset.py --no-robot

Auto-capture 50 frames::

    python record_dataset.py --auto 50
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor

from camera import RealSenseCamera
from pipeline_node import PipelineNode

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _create_session_dirs(base: str = "data") -> tuple[Path, Path, Path, Path]:
    """Create timestamped session output directories.

    :param base: Root output folder (default ``"data"``).
    :returns: Tuple of ``(session, color_dir, depth_dir, poses_dir)`` paths.
    :rtype: tuple[Path, Path, Path, Path]
    """
    session = Path(base) / time.strftime("%Y%m%d_%H%M%S")
    color_dir = session / "color"
    depth_dir = session / "depth"
    poses_dir = session / "poses"
    color_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)
    poses_dir.mkdir(parents=True, exist_ok=True)
    return session, color_dir, depth_dir, poses_dir


def _save_meta(session: Path, cam: RealSenseCamera) -> None:
    """Write camera intrinsics to ``meta.json`` inside *session*.

    :param session: Session root directory.
    :param cam: Initialised RealSenseCamera instance.
    """
    meta = {"K": cam.K.tolist(), "dist": cam.dist.tolist()}
    (session / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f" Saved intrinsics -> {session / 'meta.json'}")


def _save_frame(
    idx: int,
    color: np.ndarray,
    depth: np.ndarray,
    color_dir: Path,
    depth_dir: Path,
    poses_dir: Path,
    T: np.ndarray | None,
) -> None:
    """Save one color frame, depth map, and optional TCP pose to disk.

    :param idx: Zero-based frame index used as the filename stem.
    :param color: BGR color image as a NumPy array.
    :param depth: Depth map in millimetres as a uint16 NumPy array.
    :param color_dir: Directory for color PNG files.
    :param depth_dir: Directory for depth NPY files.
    :param poses_dir: Directory for pose NPY files.
    :param T: 4x4 homogeneous TCP transform, or None if unavailable.
    """
    name = f"{idx:05d}"
    cv2.imwrite(str(color_dir / f"{name}.png"), color)
    np.save(str(depth_dir / f"{name}.npy"), depth)
    if T is not None:
        np.save(str(poses_dir / f"{name}.npy"), T)
        pos = T[:3, 3]
        print(
            f" [{idx:05d}] color {color.shape} "
            f"TCP xyz=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m"
        )
    else:
        print(f" [{idx:05d}] color {color.shape} pose=unavailable")


# ──────────────────────────────────────────────────────────────────────────────
# Capture modes
# ──────────────────────────────────────────────────────────────────────────────


def _interactive(
    cam: RealSenseCamera,
    color_dir: Path,
    depth_dir: Path,
    poses_dir: Path,
    node: PipelineNode | None = None,
) -> int:
    """Run an interactive capture loop — press ENTER to save, q to quit.

    :param cam: Initialised RealSenseCamera instance.
    :param color_dir: Directory for color PNG files.
    :param depth_dir: Directory for depth NPY files.
    :param poses_dir: Directory for pose NPY files.
    :param node: Optional PipelineNode for TCP pose queries.
    :returns: Number of frames saved.
    :rtype: int
    """
    print("\nControls: ENTER = save frame   q + ENTER = quit\n")
    idx = 0
    while True:
        user = input(f"[{idx} saved] Press ENTER to capture (or 'q' to quit): ")
        if user.strip().lower() == "q":
            break
        color, depth = cam.capture()
        T = node.get_tcp_pose_matrix() if node else None
        _save_frame(idx, color, depth, color_dir, depth_dir, poses_dir, T)
        idx += 1
    return idx


def _auto_capture(
    cam: RealSenseCamera,
    color_dir: Path,
    depth_dir: Path,
    poses_dir: Path,
    n: int,
    interval: float = 0.2,
    node: PipelineNode | None = None,
) -> int:
    """Capture *n* frames automatically at a fixed *interval*.

    SIGINT is temporarily ignored during auto-capture to prevent Cursor IDE
    on WSL from injecting stray ``^C`` signals mid-sequence.

    :param cam: Initialised RealSenseCamera instance.
    :param color_dir: Directory for color PNG files.
    :param depth_dir: Directory for depth NPY files.
    :param poses_dir: Directory for pose NPY files.
    :param n: Number of frames to capture.
    :param interval: Seconds to wait between frames.
    :param node: Optional PipelineNode for TCP pose queries.
    :returns: Number of frames saved.
    :rtype: int
    """
    print(f"\nAuto-capturing {n} frames (interval={interval}s) ...\n")

    original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for idx in range(n):
            color, depth = cam.capture()
            T = node.get_tcp_pose_matrix() if node else None
            _save_frame(idx, color, depth, color_dir, depth_dir, poses_dir, T)
            time.sleep(interval)
    finally:
        signal.signal(signal.SIGINT, original_sigint)

    return n


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Parse arguments, initialise components, and run the chosen capture mode."""
    parser = argparse.ArgumentParser(description="Record RealSense dataset frames")
    parser.add_argument("--auto", type=int, default=0,
                        help="Number of frames for auto-capture (0 = interactive)")
    parser.add_argument("--interval", type=float, default=0.2,
                        help="Seconds between frames in auto mode")
    parser.add_argument("--output", type=str, default="data",
                        help="Root output directory")
    parser.add_argument("--no-robot", action="store_true",
                        help="Skip ROS2/robot — record camera only")
    args = parser.parse_args()

    # ── ROS2 + PipelineNode (optional) ───────────────────────────────────
    node = None
    if not args.no_robot:
        print("Starting ROS2 + PipelineNode ...")

        original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            rclpy.init()
            node = PipelineNode()
            executor = MultiThreadedExecutor()
            executor.add_node(node)
            threading.Thread(target=executor.spin, daemon=True).start()
            time.sleep(2.0)
        finally:
            signal.signal(signal.SIGINT, original_sigint)

        if not node.wait_until_connected(timeout_sec=10.0):
            print("Joint states not arriving — saving images without poses.")
            node = None

    # ── Camera ────────────────────────────────────────────────────────────
    print("Connecting to RealSense D435 ...")
    cam = RealSenseCamera()
    print(f" fx={cam.K[0, 0]:.1f}  fy={cam.K[1, 1]:.1f}")

    session, color_dir, depth_dir, poses_dir = _create_session_dirs(args.output)
    print(f" Session folder: {session}\n")
    _save_meta(session, cam)

    try:
        if args.auto > 0:
            n = _auto_capture(
                cam, color_dir, depth_dir, poses_dir,
                args.auto, args.interval, node,
            )
        else:
            n = _interactive(cam, color_dir, depth_dir, poses_dir, node)
    finally:
        cam.stop()
        if node:
            rclpy.shutdown()

    print(f"\nDone — {n} frame(s) saved to {session}/")


if __name__ == "__main__":
    main()