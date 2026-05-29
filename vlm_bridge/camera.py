"""
File: camera.py
Author: Raphael Schmidt
Date: 2026-03-01
─────────────────
RealSense D435 camera interface for the VLM pipeline.

Responsibilities:
  - Initialise depth and color streams
  - Expose camera intrinsics (K, dist) read directly from firmware
  - Capture aligned color + depth frames on demand
  - Capture colored point clouds on demand

White balance is fixed at init time to avoid the greenish color cast
from auto-white-balance settling on the first frames.

Dependencies:
  pip install pyrealsense2 numpy
"""

from __future__ import annotations

import numpy as np
import pyrealsense2 as rs


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

STREAM_WIDTH: int = 640
STREAM_HEIGHT: int = 480
STREAM_FPS: int = 30

# White balance in Kelvin — fixed to avoid green cast from auto-WB settling.
# Tune if colours look off: ~3000 = warm/orange, ~6500 = cool/blue
WHITE_BALANCE: int = 4600

# Number of frames discarded at startup so auto-exposure and white balance settle
WARMUP_FRAMES: int = 10

# Timeout for waiting on a new frame from the camera
FRAME_TIMEOUT_MS: int = 15000


# ──────────────────────────────────────────────────────────────────────────────
# Camera class
# ──────────────────────────────────────────────────────────────────────────────

class RealSenseCamera:
    """Interface for the Intel RealSense D435.

    Attributes
    ----------
    K : np.ndarray
        3×3 camera intrinsic matrix, read from firmware.
    dist : np.ndarray
        Lens distortion coefficients, read from firmware.

    Usage
    -----
        cam = RealSenseCamera()
        color, depth = cam.capture()
        cam.stop()
    """

    def __init__(self) -> None:
        self.pipeline = rs.pipeline()

        config = rs.config()
        config.enable_stream(
            rs.stream.color, STREAM_WIDTH, STREAM_HEIGHT, rs.format.bgr8, STREAM_FPS
        )
        config.enable_stream(
            rs.stream.depth, STREAM_WIDTH, STREAM_HEIGHT, rs.format.z16, STREAM_FPS
        )

        self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)

        # Read intrinsics from firmware
        profile = self.pipeline.get_active_profile()
        intr = (
            profile
            .get_stream(rs.stream.color)
            .as_video_stream_profile()
            .get_intrinsics()
        )
        self.K = np.array(
            [
                [intr.fx, 0, intr.ppx],
                [0, intr.fy, intr.ppy],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        self.dist = np.array(intr.coeffs, dtype=np.float64)

        # Fix white balance to avoid green cast from auto-WB settling
        color_sensor = profile.get_device().query_sensors()[1]
        color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
        color_sensor.set_option(rs.option.white_balance, WHITE_BALANCE)

        # ── Depth post-processing: temporal filter ────────────────────────────
        # Smooths depth across consecutive frames at the SDK level.
        # alpha: weight of current frame vs history (0.0–1.0, lower = more smoothing)
        # delta: max depth change in mm to still be considered the same surface
        self.temporal_filter = rs.temporal_filter()
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)

        # Warmup — discard first frames so auto-exposure, white balance,
        # and temporal filter history all settle
        for _ in range(WARMUP_FRAMES):
            self.pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)

    # ── Capture ───────────────────────────────────────────────────────────────

    def flush_frames(self, count: int = 15) -> None:
        """Discard buffered frames and reset the temporal filter history.

        Call this after the robot has moved and settled to ensure the depth
        and color data reflect the current scene, not a stale buffer.

        The temporal filter is re-created so its internal history starts
        fresh from the new scene — otherwise old depth values from during
        robot motion would bleed into the first captures.

        :param count: Number of frames to discard (at 30fps, 15 = ~500ms).
        """
        # Reset temporal filter history — old frames from motion would bias it
        self.temporal_filter = rs.temporal_filter()
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20.0)

        for _ in range(count):
            frames = self.pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            # Feed each frame through the temporal filter to build up fresh history
            aligned = self.align.process(frames)
            self.temporal_filter.process(aligned.get_depth_frame())

    def capture(self, depth_frames: int = 15) -> tuple[np.ndarray, np.ndarray]:
        """Capture one color frame with temporally filtered, median-averaged depth.

        Each depth frame is passed through the RealSense temporal filter
        (SDK-level smoothing across frame history) before being added to the
        stack. The final depth is the per-pixel median across all frames.

        At 30fps, 15 frames = ~500ms — fast enough for a stationary scene.

        :param depth_frames: Number of frames to median-average (default: 15).
        :returns: Tuple of (color, depth) where color is (H, W, 3) BGR uint8
            and depth is (H, W) uint16 with values in mm.
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        depth_stack = []
        color = None
        for _ in range(depth_frames):
            frames = self.pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
            aligned = self.align.process(frames)
            color = np.asanyarray(aligned.get_color_frame().get_data())

            # Apply temporal filter — smooths depth using frame history
            filtered_depth = self.temporal_filter.process(aligned.get_depth_frame())
            depth_stack.append(
                np.asanyarray(filtered_depth.get_data()).copy()
            )

        # Per-pixel median across all captured frames
        depth = np.median(np.stack(depth_stack, axis=0), axis=0).astype(np.uint16)
        return color, depth

    def capture_pointcloud(self) -> tuple[np.ndarray, np.ndarray]:
        """Capture a colored 3D point cloud.

        Points with no depth (z == 0) are removed.

        :returns: Tuple of (vertices, colors) where vertices is (N, 3) float32
            XYZ in metres and colors is (N, 3) uint8 BGR.
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        frames = self.pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
        aligned = self.align.process(frames)

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()

        pc = rs.pointcloud()
        pc.map_to(color_frame)
        points = pc.calculate(depth_frame)

        vertices = (
            np.asanyarray(points.get_vertices())
            .view(np.float32)
            .reshape(-1, 3)
        )
        colors = np.asanyarray(color_frame.get_data()).reshape(-1, 3)

        # Remove points with no depth
        mask = vertices[:, 2] > 0
        vertices = vertices[mask]
        colors = colors[mask]

        return vertices, colors

    def stop(self) -> None:
        """Release the RealSense pipeline."""
        self.pipeline.stop()


# ──────────────────────────────────────────────────────────────────────────────
# Standalone smoke test
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Smoke test: captures one frame and one point cloud, displays both.

    Usage:
        python camera.py
    """
    import sys
    import matplotlib.pyplot as plt

    print("Connecting to RealSense D435 ...")
    try:
        cam = RealSenseCamera()
        print(
            f"  Intrinsics: fx={cam.K[0, 0]:.1f}  fy={cam.K[1, 1]:.1f}  "
            f"cx={cam.K[0, 2]:.1f}  cy={cam.K[1, 2]:.1f}"
        )
        print(f"  White balance fixed at {WHITE_BALANCE} K")
    except Exception as e:
        print(f"Camera error: {e}")
        sys.exit(1)

    try:
        print("Capturing frame ...")
        color, depth = cam.capture()
        print(f"  ✓ Color frame: {color.shape}  Depth frame: {depth.shape}")
        print(f"  Center depth: {depth[STREAM_HEIGHT // 2, STREAM_WIDTH // 2]} mm")

        # Display color image
        color_rgb = color[:, :, ::-1]
        plt.figure(figsize=(8, 5))
        plt.title("RealSense D435 — RGB Image (close to continue)")
        plt.imshow(color_rgb)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

        # Point cloud
        print("Capturing point cloud ...")
        vertices, colors = cam.capture_pointcloud()
        print(f"  ✓ {len(vertices):,} points")

        try:
            import open3d as o3d
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(vertices)
            pcd.colors = o3d.utility.Vector3dVector(colors[:, ::-1] / 255.0)
            print("Opening 3D viewer — press Q to close")
            o3d.visualization.draw_geometries(
                [pcd],
                window_name="RealSense D435 — Point Cloud",
                width=1280,
                height=720,
            )
        except ImportError:
            print("open3d not installed — skipping point cloud viewer")

    finally:
        cam.stop()
        print("✓ Done")


if __name__ == "__main__":
    main()