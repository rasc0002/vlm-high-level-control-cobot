"""
File: main.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Entry point. Wires together all components and starts the GUI.

Run::

    python3 main.py

Three run modes, selected via the configuration constants below:

- ``NO_ROBOT = False``             Full pipeline: robot + camera + VLM. Default.
- ``NO_ROBOT = False, NO_CAMERA = True``
                                   Robot connected but no wrist camera (rare;
                                   dataset feeds images).
- ``NO_ROBOT = True``              Offline dev mode: no ROS, no robot, no live
                                   camera. The GUI opens with the latest
                                   dataset session pre-loaded, mode is locked
                                   to ``vision_only``, and the pipeline runs
                                   VLM inference on recorded frames only. This
                                   lets you iterate on Task 2 prompts without
                                   the robot.
"""

from __future__ import annotations

import pathlib
import signal
import sys
import threading
import time
import tkinter as tk

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from gui import PipelineGUI
from pipeline import make_executor, make_status_poll
from startup import filter_stderr, start_vlm_server

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

CALIBRATION_FILE = pathlib.Path.home() / "thesis_ws" / "calibration" / "T_ee_cam.npy"

# ── Run mode ──────────────────────────────────────────────────────────────────
# Set to True to run without the robot (offline VLM iteration on recorded
# datasets). When True, the following happen automatically:
#   - rclpy / MoveIt / gripper are never imported or initialised
#   - NO_CAMERA is forced to True (no live D435 capture)
#   - The GUI starts with mode "vision_only" selected
#   - The GUI auto-loads the latest dataset session so the first "Execute"
#     press runs the VLM on a recorded frame instead of crashing
# Flip this to False for live robot runs.
NO_ROBOT = False

# ── VLM backend selection ─────────────────────────────────────────────────────
# Stage 1 = detect all cylinders in the scene (needs good bounding-box
#           localisation — Qwen family tends to win here).
# Stage 2 = inspect a single cropped cylinder for defects (needs strong
#           visual reasoning — Gemini tends to win here).
# Set the two stages independently. Both servers are auto-started by
# start_vlm_server() if they're not already running.
# When the GUI "Two-stage inspect" toggle is OFF, only the Stage-1 backend
# is used; the Stage-2 backend still gets started so flipping the toggle
# mid-session works without restart.
VLM_BACKEND_STAGE1 = "openrouter"  # "local" | "gemini" | "openrouter"
VLM_BACKEND_STAGE2 = "openrouter"      # "local" | "gemini" | "openrouter"

# to kill the port: lsof -ti :5002 | xargs kill -9
VLM_SERVERS = {
    "local":       "http://127.0.0.1:5000",
    "gemini":      "http://127.0.0.1:5001",
    "openrouter":  "http://127.0.0.1:5002",
}

VLM_SERVER_SCRIPTS = {
    "gemini":      "vlm_server_gemini.py",
    "openrouter":  "vlm_server_openrouter.py",
}

VLM_SERVER_STAGE1 = VLM_SERVERS[VLM_BACKEND_STAGE1]
VLM_SERVER_STAGE2 = VLM_SERVERS[VLM_BACKEND_STAGE2]

# When NO_ROBOT is True we always run without a live camera (the wrist-mounted
# D435 needs the robot to be powered). Set independently when NO_ROBOT=False.
NO_CAMERA = False if not NO_ROBOT else True

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Initialise all components and launch the GUI event loop.

    SIGINT is temporarily ignored during the ROS 2 and camera init phase to
    prevent Cursor IDE on WSL from injecting stray ``^C`` signals. It is
    restored to default before ``root.mainloop()`` runs so Ctrl+C still works
    interactively.

    When ``NO_ROBOT`` is True, all ROS-related initialisation is skipped and
    the robot node reference is set to None. The pipeline already tolerates
    ``node=None`` (feasibility IK is skipped, execution is skipped) so the
    same code paths are reused.
    """
    print(f"VLM Stage 1 backend: {VLM_BACKEND_STAGE1} ({VLM_SERVER_STAGE1})")
    print(f"VLM Stage 2 backend: {VLM_BACKEND_STAGE2} ({VLM_SERVER_STAGE2})")
    if NO_ROBOT:
        print("NO_ROBOT=True — running offline: no ROS, no robot, no live camera.")
        print("                Dataset playback + VLM inference only.")

    # ── Shield startup from stray SIGINT (Cursor/WSL issue) ───────────────
    original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)

    # Declarations — populated below depending on run mode.
    node = None
    camera = None
    detector = None
    T_ee_cam = np.eye(4)
    rclpy = None  # kept as module reference for on_close shutdown

    try:
        # ── VLM servers (always needed) ───────────────────────────────────────
        if not start_vlm_server(VLM_BACKEND_STAGE1, VLM_SERVER_STAGE1, VLM_SERVER_SCRIPTS):
            print("Cannot reach Stage-1 VLM server. Exiting.")
            sys.exit(1)

        if VLM_BACKEND_STAGE2 != VLM_BACKEND_STAGE1:
            if not start_vlm_server(VLM_BACKEND_STAGE2, VLM_SERVER_STAGE2, VLM_SERVER_SCRIPTS):
                print(
                    "\u26a0 Stage-2 VLM server not reachable — two-stage "
                    "inspection will fail until it is started."
                )

        # ── Robot + ROS stack (only if NO_ROBOT is False) ─────────────────────
        if not NO_ROBOT:
            # Defer heavy ROS-related imports so offline dev machines without
            # rclpy installed can still launch the GUI.
            import rclpy as _rclpy  # noqa: PLC0415
            from rclpy.executors import MultiThreadedExecutor  # noqa: PLC0415
            from pipeline_node import PipelineNode  # noqa: PLC0415
            from startup import start_gripper_node  # noqa: PLC0415

            rclpy = _rclpy

            if not start_gripper_node():
                print("Gripper not available — dry-run / vision-only still work.")

            filter_stderr("TF_OLD_DATA", "Possible reasons")

            rclpy.init()
            node = PipelineNode()
            executor = MultiThreadedExecutor()
            executor.add_node(node)
            threading.Thread(target=executor.spin, daemon=True).start()
            time.sleep(2.0)

            try:
                T_ee_cam = np.load(str(CALIBRATION_FILE))
                print(f"Loaded T_ee_cam from {CALIBRATION_FILE}")
            except Exception as e:
                print(f"Could not load calibration: {e} — using identity")
                T_ee_cam = np.eye(4)
        else:
            # NO_ROBOT: try to load the hand-eye calibration anyway so datasets
            # recorded from the live robot still back-project correctly. If
            # missing, fall back to identity (dataset playback will warn).
            try:
                T_ee_cam = np.load(str(CALIBRATION_FILE))
                print(f"Loaded T_ee_cam from {CALIBRATION_FILE}")
            except Exception as e:
                print(f"Could not load calibration: {e} — using identity")
                T_ee_cam = np.eye(4)

        # ── Live camera + ArUco detector (only if NO_CAMERA is False) ────────
        if NO_CAMERA:
            reason = "NO_ROBOT=True" if NO_ROBOT else "NO_CAMERA=True"
            print(f"{reason} — skipping camera init")
            camera = detector = None
        else:
            from aruco_detector import ArucoDetector  # noqa: PLC0415
            from camera import RealSenseCamera  # noqa: PLC0415
            try:
                camera = RealSenseCamera()
                detector = ArucoDetector(camera.K, camera.dist)
            except Exception as e:
                print(f"Camera init failed: {e}")
                camera = detector = None

    finally:
        # Restore SIGINT before entering the GUI loop so Ctrl+C works normally.
        signal.signal(signal.SIGINT, original_sigint)

    on_execute = make_executor(
        node, camera, detector, T_ee_cam,
        VLM_SERVER_STAGE1, VLM_SERVER_STAGE2,
    )
    status_poll = make_status_poll(
        node, camera,
        VLM_SERVER_STAGE1, VLM_SERVER_STAGE2,
    )

    def on_close() -> None:
        if rclpy is not None:
            try:
                rclpy.shutdown()
            except Exception:
                pass
        if camera:
            try:
                camera.stop()
            except Exception:
                pass

    root = tk.Tk()
    gui = PipelineGUI(
        root,
        on_execute=on_execute,
        status_poll_fn=status_poll,
        on_close=on_close,
        no_camera=NO_CAMERA,
    )
    on_execute.state["gui"] = gui

    # When running offline, pre-select the Vision Only mode so the user can't
    # trigger motion commands against a disconnected robot. The GUI already
    # auto-loads the latest dataset session when ``no_camera=True``.
    if NO_ROBOT:
        try:
            gui._set_mode("vision_only")
        except Exception as e:
            print(f"\u26a0 Could not pre-select vision_only mode: {e}")

    root.mainloop()


if __name__ == "__main__":
    main()