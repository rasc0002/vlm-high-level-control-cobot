"""
File: startup.py
Author: Raphael Schmidt
────────────────────────
Lifecycle helpers: VLM server and gripper node auto-start/stop.
Imported by main.py — not run directly.

What this module provides
─────────────────────────
- filter_stderr    Redirect process stderr through a line filter to suppress
                   noisy ROS / rcutils output at the Python level.
- server_healthy   HTTP health check for the VLM API server.
- gripper_running  ROS 2 service-list check for the gripper node.
- start_vlm_server Auto-spawn the correct VLM server script for the given
                   backend, or verify a locally-started server.
- stop_vlm_server  Gracefully terminate the VLM server process.
- start_gripper_node  Launch gripper_service_node via ros2 run and wait for
                      /gripper/open and /gripper/close to appear.
- stop_gripper_node   Gracefully terminate the gripper node process.

Both stop functions are registered with atexit so they run automatically
when main.py exits.
"""

from __future__ import annotations

import atexit
import os
import subprocess
import sys
import threading
import time

import requests

# ──────────────────────────────────────────────────────────────────────────────
# Internal state
# ──────────────────────────────────────────────────────────────────────────────

_vlm_proc: subprocess.Popen | None = None
_gripper_proc: subprocess.Popen | None = None

_ROS_SOURCE = (
    "source /opt/ros/jazzy/setup.bash && "
    "source ~/thesis_ws/install/setup.bash && "
)

# ──────────────────────────────────────────────────────────────────────────────
# Health checks
# ──────────────────────────────────────────────────────────────────────────────


def server_healthy(url: str) -> bool:
    """Return True if the VLM API server responds with status ``ok``.

    :param url: Base URL of the server, e.g. ``http://localhost:8000``.
    :rtype: bool
    """
    try:
        r = requests.get(f"{url}/health", timeout=2)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def gripper_running() -> bool:
    """Return True if both ``/gripper/open`` and ``/gripper/close`` are listed.

    :rtype: bool
    """
    try:
        out = subprocess.check_output(
            ["bash", "-c", _ROS_SOURCE + "ros2 service list"],
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).decode()
        return "/gripper/open" in out and "/gripper/close" in out
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Stderr filter
# ──────────────────────────────────────────────────────────────────────────────


def filter_stderr(*filters: str) -> None:
    """Redirect stderr through a line filter to suppress noisy output.

    Drops any stderr line that contains at least one of the given *filters*.
    Works for C-level and rcutils output because it operates at the file-
    descriptor level.

    :param filters: Substrings — lines containing any of these are suppressed.
    """
    r_fd, w_fd = os.pipe()
    real_stderr = os.fdopen(os.dup(2), "w", buffering=1)
    os.dup2(w_fd, 2)
    os.close(w_fd)

    def _reader() -> None:
        with os.fdopen(r_fd, "r", buffering=1, errors="replace") as pipe:
            for line in pipe:
                if not any(f in line for f in filters):
                    real_stderr.write(line)
                    real_stderr.flush()

    threading.Thread(target=_reader, daemon=True).start()


# ──────────────────────────────────────────────────────────────────────────────
# VLM server
# ──────────────────────────────────────────────────────────────────────────────


def start_vlm_server(backend: str, url: str, scripts: dict[str, str]) -> bool:
    """Start the VLM server for the given backend.

    - ``"local"`` → health-check only (user starts the server manually).
    - Any other value → auto-spawn the matching script and wait up to 15 s
      for ``/health`` to respond.

    :param backend: Backend identifier, e.g. ``"qwen"`` or ``"local"``.
    :param url: Base URL of the server, e.g. ``http://localhost:8000``.
    :param scripts: Mapping of backend name to server script filename.
    :returns: True if the server is reachable after startup.
    :rtype: bool
    """
    global _vlm_proc

    if backend == "local":
        print("⚠ VLM backend is 'local' — expecting vlm_server.py already running.")
        if server_healthy(url):
            print(f"✓ Local VLM server reachable at {url}")
            return True
        print(f"✗ Local VLM server not reachable at {url}. Start vlm_server.py first.")
        return False

    script_name = scripts.get(backend)
    if script_name is None:
        print(f"✗ Unknown VLM backend: '{backend}'")
        return False

    if server_healthy(url):
        print(f"✓ VLM server already running at {url} — reusing.")
        return True

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), script_name)
    if not os.path.isfile(script_path):
        print(f"✗ VLM server script not found: {script_path}")
        return False

    print(f"-> Starting VLM server: {script_name} ...")
    _vlm_proc = subprocess.Popen(
        [sys.executable, script_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    for i in range(15):
        time.sleep(1)
        if server_healthy(url):
            print(f"✓ VLM server ready ({backend}) at {url} [{i + 1}s]")
            return True
        if _vlm_proc.poll() is not None:
            err = _vlm_proc.stderr.read().decode().strip()
            print(f"✗ VLM server exited early:\n{err}")
            return False

    print("✗ VLM server did not respond after 15 s")
    return False


def stop_vlm_server() -> None:
    """Gracefully terminate the VLM server process if it is still running."""
    if _vlm_proc is not None and _vlm_proc.poll() is None:
        print("-> Stopping VLM server...")
        _vlm_proc.terminate()
        try:
            _vlm_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _vlm_proc.kill()
        print("✓ VLM server stopped.")


# ──────────────────────────────────────────────────────────────────────────────
# Gripper node
# ──────────────────────────────────────────────────────────────────────────────


def start_gripper_node() -> bool:
    """Kill any stale gripper node, then launch a fresh one via ``ros2 run``.

    Polls ``/gripper/open`` and ``/gripper/close`` for up to 15 s to confirm
    the node is ready.

    :returns: True if the gripper services appeared within the timeout.
    :rtype: bool
    """
    global _gripper_proc

    subprocess.run(["pkill", "-f", "gripper_service_node"], stderr=subprocess.DEVNULL)
    time.sleep(1.5)

    print("-> Starting gripper_service_node ...")
    cmd = _ROS_SOURCE + "ros2 run vlm_bridge gripper_service_node"
    _gripper_proc = subprocess.Popen(
        ["bash", "-c", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    for i in range(15):
        time.sleep(1)
        if gripper_running():
            print(f"✓ Gripper services ready [{i + 1}s]")
            time.sleep(2.0)
            return True
        if _gripper_proc.poll() is not None:
            err = _gripper_proc.stderr.read().decode().strip()
            print(f"✗ Gripper node exited early:\n{err}")
            return False

    print("✗ Gripper node did not appear after 15 s")
    return False


def stop_gripper_node() -> None:
    """Gracefully terminate the gripper node process if it is still running."""
    if _gripper_proc is not None and _gripper_proc.poll() is None:
        print("-> Stopping gripper node...")
        _gripper_proc.terminate()
        try:
            _gripper_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _gripper_proc.kill()
        print("✓ Gripper node stopped.")


# ──────────────────────────────────────────────────────────────────────────────
# Register cleanup
# ──────────────────────────────────────────────────────────────────────────────

atexit.register(stop_vlm_server)
atexit.register(stop_gripper_node)