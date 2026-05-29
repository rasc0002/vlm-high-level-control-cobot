#!/usr/bin/env python3
"""
File: moveitpy_ur_smoketest.py
Author: Raphael Schmidt
Date: 2026-02-21

Purpose:
  Test node for UR10e + MoveIt2 + RG6 gripper.
  - Opens gripper
  - Moves to target joint position
  - Closes gripper
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint, MotionPlanRequest
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
import sys
import time


class SimpleMoveItTest(Node):
    def __init__(self):
        super().__init__('simple_moveit_test')
        self.action_client = ActionClient(self, MoveGroup, '/move_action')
        self.joint_state = None
        self.sub = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        # Gripper clients
        self.open_client  = self.create_client(Trigger, '/gripper/open')
        self.close_client = self.create_client(Trigger, '/gripper/close')

    def joint_state_callback(self, msg):
        self.joint_state = msg

    def wait_for_joint_states(self):
        print("Waiting for joint states...")
        while self.joint_state is None:
            rclpy.spin_once(self, timeout_sec=0.1)
        print(f"✓ Got joint states: {self.joint_state.name}")

    def gripper_open(self):
        print("→ Opening gripper...")
        if not self.open_client.wait_for_service(timeout_sec=3.0):
            print("✗ /gripper/open service not available")
            return
        self.open_client.call_async(Trigger.Request())
        time.sleep(2.0)  # wait for gripper to fully open
        print("✓ Gripper opened")

    def gripper_close(self):
        print("→ Closing gripper...")
        if not self.close_client.wait_for_service(timeout_sec=3.0):
            print("✗ /gripper/close service not available")
            return
        self.close_client.call_async(Trigger.Request())
        time.sleep(2.0)  # wait for gripper to fully close
        print("✓ Gripper closed")

    def plan_and_execute(self):
        print("\nWaiting for move_group action server...")
        self.action_client.wait_for_server()
        print("✓ Connected to move_group")

        goal_msg = MoveGroup.Goal()
        goal_msg.request = MotionPlanRequest()
        goal_msg.request.group_name = "ur_manipulator"
        goal_msg.request.num_planning_attempts = 10
        goal_msg.request.allowed_planning_time = 5.0
        goal_msg.request.max_velocity_scaling_factor = 0.1
        goal_msg.request.max_acceleration_scaling_factor = 0.1

        joint_names = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                       "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
        joint_values = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]

        constraints = Constraints()
        for name, value in zip(joint_names, joint_values):
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = value
            jc.tolerance_above = 0.01
            jc.tolerance_below = 0.01
            jc.weight = 1.0
            constraints.joint_constraints.append(jc)

        goal_msg.request.goal_constraints.append(constraints)
        goal_msg.planning_options.plan_only = False

        print("Sending goal...")
        future = self.action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future)
        goal_handle = future.result()

        if not goal_handle.accepted:
            print("✗ Goal rejected")
            return False

        print("✓ Goal accepted, waiting for result...")
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        result = result_future.result().result
        print(f"✓ Result: {result.error_code.val}")
        return result.error_code.val == 1


def main():
    rclpy.init()
    node = SimpleMoveItTest()

    try:
        node.wait_for_joint_states()

        # Step 1: Open gripper before moving
        node.gripper_open()

        # Step 2: Move to target position
        success = node.plan_and_execute()
        if not success:
            print("✗ Motion planning failed")
            return 1

        print("✓ Motion succeeded!")

        # Step 3: Close gripper at target position
        node.gripper_close()

        print("✓ Full sequence complete!")
        return 0

    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
