"""
File: gripper_service_node.py
Author: Raphael Schmidt
Date: 2026-03-01
──────────────────────────────
ROS 2 service node that exposes two Trigger services to open and close the
OnRobot RG6 gripper via digital I/O on the UR10e controller.

Services:
  /gripper/open   (std_srvs/Trigger)  →  sets digital output HIGH
  /gripper/close  (std_srvs/Trigger)  →  sets digital output LOW

Feedback protocol:
  Before sending the gripper command, the node clears digital_out(1) (LOW).
  The URScript GripperThread sets digital_out(1) HIGH after RG6() completes.
  pipeline_node.py polls digital_out(1) via IOStates to detect completion.

The node forwards commands to the UR RTDE I/O controller via:
  /io_and_status_controller/set_io  (ur_msgs/SetIO)

Run:
    ros2 run <package> gripper_service_node
"""

from __future__ import annotations

import time

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger
from ur_msgs.srv import SetIO


class GripperServiceNode(Node):
    """ROS 2 node that wraps gripper open/close as Trigger services."""

    def __init__(self) -> None:
        super().__init__("gripper_service_node")

        self.cb_group = ReentrantCallbackGroup()

        self.io_client = self.create_client(
            SetIO,
            "/io_and_status_controller/set_io",
            callback_group=self.cb_group,
        )
        while not self.io_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn("Waiting for /io_and_status_controller/set_io...")

        self.create_service(
            Trigger, "/gripper/open", self.open_cb, callback_group=self.cb_group,
        )
        self.create_service(
            Trigger, "/gripper/close", self.close_cb, callback_group=self.cb_group,
        )

        self.get_logger().info("Gripper service node ready (feedback on digital_out 1).")

    def _set_io(self, pin: int, state: float) -> None:
        """Send a single digital output command — fire and forget."""
        req = SetIO.Request()
        req.fun = 1        # digital output function
        req.pin = pin
        req.state = state
        self.io_client.call_async(req)
        time.sleep(0.3)

    def _set_gripper(self, state: float) -> None:
        """Clear feedback pin, then send gripper command.

        Step 1: digital_out(1) LOW  — tells pipeline_node the gripper is busy.
        Step 2: digital_out(0)      — the actual open/close command.
        The URScript GripperThread sets digital_out(1) HIGH when done.
        """
        self._set_io(1, 0.0)   # clear feedback pin
        self._set_io(0, state)  # send gripper command

    def open_cb(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        """Handle /gripper/open service calls."""
        self.get_logger().info("Gripper → OPEN")
        self._set_gripper(1.0)
        response.success = True
        response.message = "Gripper open command sent"
        return response

    def close_cb(
        self,
        request: Trigger.Request,
        response: Trigger.Response,
    ) -> Trigger.Response:
        """Handle /gripper/close service calls."""
        self.get_logger().info("Gripper → CLOSE")
        self._set_gripper(0.0)
        response.success = True
        response.message = "Gripper close command sent"
        return response


def main() -> None:
    """Initialise ROS 2, spin the gripper service node, and shut down cleanly."""
    rclpy.init()
    node = GripperServiceNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    rclpy.shutdown()


if __name__ == "__main__":
    main()