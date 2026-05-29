"""
File: start_robot.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Standalone script to start the UR driver and MoveIt.
Run this ONCE before starting main.py — it keeps running in the background.

Usage::

    python3 start_robot.py

Sequence:

1. Starts UR robot driver.
2. Waits — prompts you to press RUN on the teach pendant.
3. Confirms joint states are flowing.
4. Starts MoveIt.

Keep this terminal open. Close it only when done with the robot entirely.
main.py can be started/stopped freely without affecting the driver or MoveIt.
"""

from __future__ import annotations

import signal
import subprocess
import sys
import time

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

ROBOT_IP = "192.168.1.100"
UR_TYPE = "ur10e"
LAUNCH_RVIZ = True

ROS_SOURCE = (
    "source /opt/ros/jazzy/setup.bash && "
    "source ~/thesis_ws/install/setup.bash && "
)

# Suppress noisy log lines that do not indicate real errors.
_LOG_FILTER = "2>&1 | grep -Ev 'TF_OLD_DATA|Possible reasons'"

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _service_exists(service: str) -> bool:
    """Return True if *service* appears in the current ROS 2 service list.

    :param service: Full service name, e.g. ``/io_and_status_controller/set_io``.
    :rtype: bool
    """
    try:
        out = subprocess.check_output(
            ["bash", "-c", ROS_SOURCE + "ros2 service list"],
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).decode()
        return service in out
    except Exception:
        return False


def _action_exists(action: str) -> bool:
    """Return True if *action* appears in the current ROS 2 action list.

    :param action: Full action name, e.g. ``/move_action``.
    :rtype: bool
    """
    try:
        out = subprocess.check_output(
            ["bash", "-c", ROS_SOURCE + "ros2 action list"],
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).decode()
        return action in out
    except Exception:
        return False


def _joint_states_flowing() -> bool:
    """Return True if ``/joint_states`` has at least one active publisher."""
    try:
        out = subprocess.check_output(
            ["bash", "-c", ROS_SOURCE + "ros2 topic info /joint_states"],
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).decode()
        for line in out.splitlines():
            if "Publisher count" in line:
                count = int(line.split(":")[1].strip())
                return count > 0
    except Exception:
        pass
    return False


# ──────────────────────────────────────────────────────────────────────────────
# Startup steps
# ──────────────────────────────────────────────────────────────────────────────


def start_driver() -> subprocess.Popen:
    """Kill any stale driver process, then launch the UR robot driver.

    Polls ``/io_and_status_controller/set_io`` for up to 20 s to confirm
    the driver is ready.

    :returns: The driver subprocess handle.
    :rtype: subprocess.Popen
    """
    subprocess.run(["pkill", "-f", "ur_control.launch.py"], stderr=subprocess.DEVNULL)
    time.sleep(1.5)

    print(f"-> Starting UR driver ({UR_TYPE} @ {ROBOT_IP}) ...")
    cmd = (
        ROS_SOURCE
        + f"ros2 launch ur_robot_driver ur_control.launch.py "
        f"ur_type:={UR_TYPE} robot_ip:={ROBOT_IP} launch_rviz:=false "
        + _LOG_FILTER
    )

    proc = subprocess.Popen(["bash", "-c", cmd])

    for i in range(20):
        time.sleep(1)
        if _service_exists("/io_and_status_controller/set_io"):
            print(f"UR driver ready [{i + 1}s]")
            return proc
        if proc.poll() is not None:
            print("UR driver exited early. Check robot connection.")
            sys.exit(1)

    print("UR driver did not respond after 20 s. Is the robot reachable?")
    sys.exit(1)


def wait_for_pendant() -> None:
    """Block until joint states are flowing or a 60 s timeout expires.

    Prints a prompt reminding the operator to press RUN on the teach pendant.
    SIGINT is temporarily ignored during this wait to prevent Cursor IDE on
    WSL from injecting stray ``^C`` signals.
    """
    print()
    print("=" * 50)
    print(" Press RUN on the teach pendant now.")
    print("=" * 50)
    print(" Waiting for joint states (up to 60 s)...")

    original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        deadline = time.time() + 60
        while time.time() < deadline:
            if _joint_states_flowing():
                print("Robot running — joint states confirmed.")
                return
            time.sleep(1)
    finally:
        signal.signal(signal.SIGINT, original_sigint)

    print("Timed out. Did you press Run on the pendant?")
    sys.exit(1)


def start_moveit() -> subprocess.Popen | None:
    """Launch MoveIt unless ``/move_action`` is already available.

    Polls ``/move_action`` for up to 30 s to confirm MoveIt is ready.
    SIGINT is temporarily ignored during this wait to prevent Cursor IDE on
    WSL from injecting stray ``^C`` signals.

    :returns: The MoveIt subprocess handle, or None if already running.
    :rtype: subprocess.Popen | None
    """
    if _action_exists("/move_action"):
        print("MoveIt already running — skipping.")
        return None

    subprocess.run(["pkill", "-f", "ur_moveit.launch.py"], stderr=subprocess.DEVNULL)
    time.sleep(1.5)

    rviz = "true" if LAUNCH_RVIZ else "false"
    print(f"-> Starting MoveIt (rviz={rviz}) ...")
    cmd = (
        ROS_SOURCE
        + f"ros2 launch ur_moveit_config ur_moveit.launch.py "
        f"ur_type:={UR_TYPE} launch_rviz:={rviz} "
        + _LOG_FILTER
    )

    proc = subprocess.Popen(["bash", "-c", cmd])

    original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for i in range(30):
            time.sleep(1)
            if _action_exists("/move_action"):
                print(f"MoveIt ready [{i + 1}s]")
                return proc
            if proc.poll() is not None:
                print("MoveIt exited early.")
                sys.exit(1)
    finally:
        signal.signal(signal.SIGINT, original_sigint)

    print("MoveIt did not respond after 30 s.")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    """Start the UR driver and MoveIt, then keep them alive until Ctrl+C."""
    print("-" * 50)
    print(" UR10e Robot Startup")
    print("-" * 50)

    driver_proc = start_driver()
    wait_for_pendant()
    moveit_proc = start_moveit()

    print()
    print("-" * 50)
    print(" Robot stack is ready.")
    print(" You can now start main.py in a separate terminal.")
    print(" Keep this terminal open to keep the driver running.")
    print("-" * 50)

    try:
        while True:
            time.sleep(5)
            if driver_proc and driver_proc.poll() is not None:
                print("UR driver died unexpectedly — restarting...")
                driver_proc = start_driver()
            if moveit_proc and moveit_proc.poll() is not None:
                print("MoveIt died unexpectedly — restarting...")
                moveit_proc = start_moveit()
    except KeyboardInterrupt:
        print("\n-> Shutting down robot stack...")
        for proc in [moveit_proc, driver_proc]:
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        print("Done.")


if __name__ == "__main__":
    main()