"""
File: hand_eye_calibration.py
Author: Raphael Schmidt
Date: 2026-03-13
────────────────────────────
Eye-in-hand hand-eye calibration using a fixed ChArUco board.

Theory
------
The hand-eye equation (eye-in-hand variant):

    T_base_ee_i @ T_ee_cam @ T_cam_board_i = T_base_board (constant)

Rearranging for two poses i, j:

    inv(T_base_ee_i) @ T_base_ee_j @ T_ee_cam
    = T_ee_cam @ T_cam_board_i @ inv(T_cam_board_j)

This is the classic AX = XB form solved by cv2.calibrateHandEye (TSAI method).
No knowledge of T_base_board is required — only relative motions matter.

Procedure
---------
1. Place the ChArUco board flat on the table — it must NOT move during calibration.
2. Run this script (with driver, MoveIt, and gripper_service_node running).
3. Move the robot manually on the pendant to a position where the camera
   can see the board (different heights, tilts, lateral offsets are good).
4. Press Enter — the script captures the image and detects the board.
5. Repeat for at least 8 poses (more is better, 12–15 is ideal).
   Good poses: vary height (30–60 cm above board), vary lateral offset,
   vary small tilts (~15°). Avoid poses where the board fills <30% of frame.
6. After enough poses, type 's' and Enter to solve and save.

Output
------
~/thesis_ws/calibration/T_ee_cam.npy — 4×4 float64 homogeneous transform
camera frame → end-effector frame

Dependencies
------------
source /opt/ros/jazzy/setup.bash
source ~/thesis_ws/install/setup.bash
# then activate venv
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import threading
import time

# Must be set before rclpy is imported.
os.environ["RCUTILS_LOGGING_MIN_SEVERITY"] = "ERROR"

# Filter TF_OLD_DATA spam — must happen before rclpy import.
_real_stderr = sys.__stderr__


class _TFFilter(io.TextIOWrapper):
    """Stderr wrapper that suppresses TF_OLD_DATA noise from the ROS tf2 stack."""

    def write(self, s: str) -> int:
        """Suppress known spam lines; delegate everything else to real stderr."""
        if "TF_OLD_DATA" in s or "Possible reasons" in s:
            return len(s)
        return _real_stderr.write(s)

    def flush(self) -> None:
        """Flush the underlying real stderr."""
        _real_stderr.flush()


sys.stderr = _TFFilter(_real_stderr.buffer, line_buffering=True)

import numpy as np
import cv2

import rclpy
from rclpy.executors import MultiThreadedExecutor

# Local modules (same package)
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from camera import RealSenseCamera
from aruco_detector import ArucoDetector
from pipeline_node import PipelineNode

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

CALIBRATION_DIR = pathlib.Path.home() / "thesis_ws" / "calibration"
OUTPUT_PATH = CALIBRATION_DIR / "T_ee_cam2.npy"

MIN_POSES = 8

# ──────────────────────────────────────────────────────────────────────────────
# Transform helpers
# ──────────────────────────────────────────────────────────────────────────────


def T_to_Rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a 4×4 homogeneous transform into its rotation and translation parts.

    :param T: 4×4 transform matrix.
    :returns: (R, t) where R is 3×3 and t is 3×1.
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    return T[:3, :3].copy(), T[:3, 3:4].copy()


def Rt_to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Combine a 3×3 rotation and 3×1 translation into a 4×4 transform.

    :param R: 3×3 rotation matrix.
    :param t: 3×1 translation vector.
    :returns: 4×4 homogeneous transform.
    :rtype: np.ndarray
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t.ravel()
    return T


def reprojection_error(
    T_ee_cam: np.ndarray,
    T_base_ee_list: list[np.ndarray],
    T_cam_board_list: list[np.ndarray],
) -> float:
    """Compute the board-origin consistency error across all captured poses.

    For a perfect calibration all T_base_board estimates should be identical.
    The standard deviation of their positions is returned as the error.

    :param T_ee_cam: Candidate hand-eye transform (camera → end-effector).
    :param T_base_ee_list: End-effector poses in base frame.
    :param T_cam_board_list: Board poses in camera frame.
    :returns: Scalar reprojection error in metres.
    :rtype: float
    """
    positions = [
        (T_base_ee @ T_ee_cam @ T_cam_board)[:3, 3]
        for T_base_ee, T_cam_board in zip(T_base_ee_list, T_cam_board_list)
    ]
    std = np.std(np.array(positions), axis=0)
    return float(np.linalg.norm(std))


# ──────────────────────────────────────────────────────────────────────────────
# Main calibration session
# ──────────────────────────────────────────────────────────────────────────────


def run_calibration() -> None:
    """Run an interactive hand-eye calibration session.

    Connects to the ROS 2 node and RealSense camera, collects pose pairs
    (robot TCP + ChArUco board detection) via keyboard input, then solves
    and saves the best T_ee_cam transform to OUTPUT_PATH.
    """
    # ── ROS 2 setup ───────────────────────────────────────────────────────────
    print("\n=== Hand-Eye Calibration ===\n")
    print("Starting ROS2 node ...")
    rclpy.init()
    node = PipelineNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()
    time.sleep(2.0)

    print("Waiting for robot connection ...")
    if not node.wait_until_connected(timeout_sec=15.0):
        print("✗ Robot not connected. Is the driver running?")
        executor.shutdown()
        rclpy.shutdown()
        return
    print("✓ Robot connected\n")

    # ── Camera + detector setup ───────────────────────────────────────────────
    print("Starting camera ...")
    cam = RealSenseCamera()
    detector = ArucoDetector(
        camera_matrix=cam.K,
        dist_coeffs=cam.dist,
    )
    print("✓ Camera ready\n")

    # ── Output directory ──────────────────────────────────────────────────────
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)

    # ── Pose collection ───────────────────────────────────────────────────────
    T_base_ee_list: list[np.ndarray] = []
    T_cam_board_list: list[np.ndarray] = []

    print("─" * 60)
    print("INSTRUCTIONS")
    print("─" * 60)
    print("• Move the robot to a position where the camera can see the board.")
    print("• Good poses: vary height (30–60 cm), lateral offsets, small tilts.")
    print("• Press Enter to capture a pose.")
    print("• Type 's' + Enter to solve after collecting enough poses.")
    print("• Type 'q' + Enter to quit without saving.")
    print(f"• Minimum poses required: {MIN_POSES}")
    print("─" * 60)
    print()

    while True:
        n = len(T_base_ee_list)
        user = input(f"[{n} poses captured] Enter=capture s=solve q=quit : ").strip().lower()

        if user == 'q':
            print("Quitting without saving.")
            break

        if user == 's':
            if n < MIN_POSES:
                print(f"  ✗ Need at least {MIN_POSES} poses (have {n}). Keep capturing.")
                continue
            _solve_and_save(T_base_ee_list, T_cam_board_list)
            break

        # ── Capture pose ──────────────────────────────────────────────────────
        time.sleep(0.5)
        T_base_ee = node.get_tcp_pose_matrix()

        # Validate pose before accessing its values.
        if T_base_ee is None:
            print("  ✗ Could not read TCP pose from TF2. Is MoveIt running?")
            continue

        if T_base_ee_list:
            last_pos = T_base_ee_list[-1][:3, 3]
            curr_pos = T_base_ee[:3, 3]
            if np.linalg.norm(curr_pos - last_pos) < 0.02:  # 20 mm threshold
                print("  ⚠ Robot has barely moved — reposition before capturing.")
                continue

        color, _depth = cam.capture()
        result = detector.detect_charuco(color)

        if not result.success:
            print("  ✗ ChArUco board not detected — reposition robot and try again.")
            _show_debug(color, None)
            continue

        T_cam_board = result.T_cam_board
        dist_to_board = np.linalg.norm(T_cam_board[:3, 3])

        if dist_to_board < 0.25:
            print(f"  ⚠ Too close to board ({dist_to_board * 100:.1f} cm) — move further away (>25 cm).")
            continue

        T_base_ee_list.append(T_base_ee)
        T_cam_board_list.append(T_cam_board)

        pos = T_base_ee[:3, 3]
        print(f"  ✓ Pose {n + 1} captured")
        print(f"    EE position    : x={pos[0]:.3f}  y={pos[1]:.3f}  z={pos[2]:.3f} [m]")
        print(f"    Dist cam→board : {dist_to_board:.3f} m")

        _show_debug(color, result.annotated_image)

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cam.stop()
    executor.shutdown()
    rclpy.shutdown()
    print("\nDone.")


def _solve_and_save(
    T_base_ee_list: list[np.ndarray],
    T_cam_board_list: list[np.ndarray],
) -> None:
    """Run cv2.calibrateHandEye with multiple methods and save the best result.

    Evaluates TSAI, PARK, HORAUD and ANDREFF methods, picks the one with the
    lowest reprojection error, prints diagnostics, and writes OUTPUT_PATH.

    :param T_base_ee_list: End-effector poses in base frame.
    :param T_cam_board_list: Board poses in camera frame.
    """
    n = len(T_base_ee_list)
    print(f"\nSolving hand-eye calibration with {n} poses ...")

    R_g2b = [T[:3, :3] for T in T_base_ee_list]
    t_g2b = [T[:3, 3:4] for T in T_base_ee_list]
    R_t2c = [T[:3, :3] for T in T_cam_board_list]
    t_t2c = [T[:3, 3:4] for T in T_cam_board_list]

    methods: dict[str, int] = {
        "TSAI":    cv2.CALIB_HAND_EYE_TSAI,
        "PARK":    cv2.CALIB_HAND_EYE_PARK,
        "HORAUD":  cv2.CALIB_HAND_EYE_HORAUD,
        "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
    }

    best_method: str | None = None
    best_error = float("inf")
    best_T: np.ndarray | None = None

    for name, method in methods.items():
        try:
            R_c2g, t_c2g = cv2.calibrateHandEye(
                R_g2b, t_g2b, R_t2c, t_t2c, method=method,
            )
            T_ee_cam = Rt_to_T(R_c2g, t_c2g)
            err = reprojection_error(T_ee_cam, T_base_ee_list, T_cam_board_list)
            print(f"  {name:10s}  reprojection error: {err * 1000:.2f} mm")
            if err < best_error:
                best_error = err
                best_method = name
                best_T = T_ee_cam
        except Exception as e:
            print(f"  {name:10s}  failed: {e}")

    if best_T is None:
        print("✗ All methods failed. Calibration not saved.")
        return

    print(f"\nBest method : {best_method}  (error: {best_error * 1000:.2f} mm)")
    print(f"\nT_ee_cam (camera → end-effector):")
    print(best_T)
    print(f"\nTranslation [m]: {best_T[:3, 3]}")

    dist = np.linalg.norm(best_T[:3, 3])
    if dist < 0.01 or dist > 0.60:
        print(
            f"\n⚠ WARNING: camera-to-EE distance is {dist * 100:.1f} cm — "
            "this seems wrong. Check that the board did not move during calibration.",
        )
    else:
        print(f"Camera-to-EE distance: {dist * 100:.1f} cm ✓ plausible")

    np.save(str(OUTPUT_PATH), best_T)
    print(f"\n✓ Saved to {OUTPUT_PATH}")


def _show_debug(color: np.ndarray, annotated: np.ndarray | None) -> None:
    """Save the last captured frame to disk for visual inspection.

    Writes a 640×480 JPEG to ~/thesis_ws/calibration/last_capture.jpg.

    :param color: Raw colour frame from the camera.
    :param annotated: Board-annotated frame, or None to fall back to color.
    """
    display = annotated if annotated is not None else color
    small = cv2.resize(display, (640, 480))
    out_path = pathlib.Path.home() / "thesis_ws" / "calibration" / "last_capture.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), small)
    print(f"  → Debug image saved to {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Entry point for interactive hand-eye calibration."""
    run_calibration()


if __name__ == "__main__":
    main()