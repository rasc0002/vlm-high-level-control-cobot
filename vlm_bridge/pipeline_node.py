"""
File: pipeline_node.py
Author: Raphael Schmidt
Date: 2026-03-02
────────────────
ROS2 node that owns all robot communication for the VLM pipeline.

Responsibilities:
  - Receive joint states
  - Read TCP pose via TF2  (base_link → tool0)
  - Open / close gripper   (Trigger services)
  - Plan and execute joint-space motion  (MoveGroup action)
  - Plan and execute Cartesian motion    (MoveGroup action)

This class has no perception, VLM, or GUI logic.
It is the single point of contact between the venv pipeline and ROS2.

Communication pattern mirrors moveitpy_ur_smoketest.py:
  - ActionClient  → /move_action
  - ServiceClient → /gripper/open
  - ServiceClient → /gripper/close
  - Subscriber    → /joint_states
  - TF2 listener  → base_link → tool0

Dependencies (sourced before activating venv):
  source /opt/ros/jazzy/setup.bash
  source ~/thesis_ws/install/setup.bash
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import ReentrantCallbackGroup

from moveit_msgs.action import MoveGroup, MoveGroupSequence
from moveit_msgs.msg import (
    Constraints, JointConstraint, MotionPlanRequest,
    PositionConstraint, OrientationConstraint,
    MotionSequenceRequest, MotionSequenceItem,
)
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Pose, Point, Quaternion
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

import tf2_ros
from geometry_msgs.msg import TransformStamped

try:
    from ur_msgs.msg import IOStates
    _HAS_IO_STATES = True
except ImportError:
    _HAS_IO_STATES = False


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

MOVE_GROUP_NAME   = "ur_manipulator"
TCP_FRAME         = "tool0"
BASE_FRAME        = "base_link"

# MoveIt planning parameters
PLANNING_ATTEMPTS = 30
PLANNING_TIME     = 15.0       # [s]
VELOCITY_SCALE    = 0.50      # 50 % of max velocity
ACCEL_SCALE       = 0.50      # 50 % of max acceleration

# Joint tolerance for joint-space goals
JOINT_TOLERANCE   = 0.01      # [rad]

# Cartesian goal tolerances
POS_TOLERANCE     = 0.005     # [m]   5 mm sphere — used for precise pick/place
ORI_TOLERANCE     = 0.01      # [rad] per axis

# Home position
HOME_JOINT_NAMES  = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint",      "wrist_2_joint",       "wrist_3_joint",
]
HOME_JOINT_VALUES = [3.131896, -1.575453, 1.577339, -1.570052, -1.571518, 3.526323]

# TCP pose at home position (base_link frame) — read once with read_pose.py
# Used for Cartesian-blended returns to home via move_sequence
# Format: (x, y, z, qx, qy, qz, qw)
# Leave as None to skip Cartesian home and use joint-space only
HOME_TCP_POSE = (-0.68412705, -0.17317657, 0.47812629,
                 -5.54889264e-01, 8.31923041e-01, -4.88678344e-04, 1.31105275e-03)

# Distance from tool0 frame to gripper tip along tool0 z-axis.
TCP_Z_OFFSET = 0.322


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────

def _quaternion_to_T(tx, ty, tz, qx, qy, qz, qw) -> np.ndarray:
    """Convert translation + quaternion to 4×4 homogeneous transform."""
    n  = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
    T  = np.eye(4, dtype=np.float64)
    T[0, 0] = 1 - 2*(qy**2 + qz**2)
    T[0, 1] =     2*(qx*qy - qz*qw)
    T[0, 2] =     2*(qx*qz + qy*qw)
    T[1, 0] =     2*(qx*qy + qz*qw)
    T[1, 1] = 1 - 2*(qx**2 + qz**2)
    T[1, 2] =     2*(qy*qz - qx*qw)
    T[2, 0] =     2*(qx*qz - qy*qw)
    T[2, 1] =     2*(qy*qz + qx*qw)
    T[2, 2] = 1 - 2*(qx**2 + qy**2)
    T[:3, 3] = [tx, ty, tz]
    return T


# ──────────────────────────────────────────────────────────────────────────────
# PipelineNode
# ──────────────────────────────────────────────────────────────────────────────

class PipelineNode(Node):
    """
    ROS2 node owning all robot communication for the VLM pipeline.

    Run inside a MultiThreadedExecutor in a background thread:

        rclpy.init()
        node     = PipelineNode()
        executor = MultiThreadedExecutor()
        executor.add_node(node)
        ros_thread = threading.Thread(target=executor.spin, daemon=True)
        ros_thread.start()

    Then call methods from any thread:

        T = node.get_tcp_pose_matrix()
        node.gripper_open()
        node.move_to_joint_goal(names, values)
        node.gripper_close()
    """

    def __init__(self):
        super().__init__("vlm_pipeline_node")
        cb = ReentrantCallbackGroup()

        # ── Subscribers ───────────────────────────────────────────────────────
        self.joint_state: JointState | None = None
        self.create_subscription(
            JointState, "/joint_states", self._joint_state_cb, 10,
            callback_group=cb,
        )

        # ── Gripper feedback via digital_out(1) ──────────────────────────────
        self._FEEDBACK_PIN = 1          # digital output pin index
        self._FEEDBACK_TIMEOUT = 5.0    # max seconds to wait [s]
        self._FEEDBACK_FALLBACK = 1.5   # fallback sleep if no IOStates [s]
        self._gripper_feedback: bool | None = None
        self._io_states_received = False

        if _HAS_IO_STATES:
            self.create_subscription(
                IOStates,
                "/io_and_status_controller/io_states",
                self._io_states_cb,
                10,
                callback_group=cb,
            )

        # ── TF2 ───────────────────────────────────────────────────────────────
        self.tf_buffer   = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # ── Action client ─────────────────────────────────────────────────────
        self.move_client = ActionClient(
            self, MoveGroup, "/move_action", callback_group=cb
        )
        self.sequence_client = ActionClient(
            self, MoveGroupSequence, "/sequence_move_group", callback_group=cb
        )

        # ── Service clients ───────────────────────────────────────────────────
        self.open_client  = self.create_client(
            Trigger, "/gripper/open",  callback_group=cb
        )
        self.close_client = self.create_client(
            Trigger, "/gripper/close", callback_group=cb
        )

        self.get_logger().info("PipelineNode ready")

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _joint_state_cb(self, msg: JointState):
        self.joint_state = msg

    def _io_states_cb(self, msg) -> None:
        """Store the feedback pin state from IOStates."""
        self._io_states_received = True
        try:
            outs = msg.digital_out_states
            if outs and len(outs) > self._FEEDBACK_PIN:
                self._gripper_feedback = bool(outs[self._FEEDBACK_PIN].state)
        except Exception:
            pass

    def _wait_gripper_done(self) -> bool:
        """Poll until the feedback pin (digital_out 1) goes HIGH.

        Falls back to a fixed sleep if IOStates is not available.
        Polls at 50ms — same interval as all other busy-waits in this node.
        """
        if not _HAS_IO_STATES or not self._io_states_received:
            self.get_logger().info(
                f"Gripper feedback not available — fallback wait "
                f"{self._FEEDBACK_FALLBACK}s"
            )
            time.sleep(self._FEEDBACK_FALLBACK)
            return False

        deadline = time.time() + self._FEEDBACK_TIMEOUT
        while time.time() < deadline:
            if self._gripper_feedback is True:
                return True
            time.sleep(0.05)

        self.get_logger().warning(
            f"Gripper feedback timeout after {self._FEEDBACK_TIMEOUT}s — "
            "continuing anyway"
        )
        return False

    # ── Status ────────────────────────────────────────────────────────────────

    def is_connected(self) -> bool:
        """True once joint states are arriving from the driver."""
        return self.joint_state is not None

    def wait_until_connected(self, timeout_sec: float = 10.0) -> bool:
        """
        Block until joint states arrive or timeout expires.
        Returns True if connected, False if timed out.
        """
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            if self.is_connected():
                return True
            time.sleep(0.1)
        return False

    # ── TCP pose ──────────────────────────────────────────────────────────────

    def get_tcp_pose_matrix(self, retries: int = 10, retry_delay: float = 0.2) -> np.ndarray | None:
        """
        Return the current 4×4 homogeneous transform base_link → tool0.
        Retries up to retries times with retry_delay seconds between attempts.
        Returns None if TF is not available after all retries.
        """
        for _ in range(retries):
            try:
                tf: TransformStamped = self.tf_buffer.lookup_transform(
                    BASE_FRAME, TCP_FRAME, rclpy.time.Time()
                )
                t = tf.transform.translation
                q = tf.transform.rotation
                return _quaternion_to_T(t.x, t.y, t.z, q.x, q.y, q.z, q.w)
            except Exception:
                time.sleep(retry_delay)
        return None

    # ── Gripper ───────────────────────────────────────────────────────────────

    def gripper_open(self) -> bool:
        """Open the gripper. Waits for feedback pin or falls back to fixed sleep."""
        if not self.open_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().error("/gripper/open service not available")
            return False
        self._gripper_feedback = None
        future = self.open_client.call_async(Trigger.Request())
        deadline = time.time() + 5.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        self._wait_gripper_done()
        return True

    def gripper_close(self) -> bool:
        """Close the gripper. Waits for feedback pin or falls back to fixed sleep."""
        if not self.close_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().error("/gripper/close service not available")
            return False
        self._gripper_feedback = None
        future = self.close_client.call_async(Trigger.Request())
        deadline = time.time() + 5.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        self._wait_gripper_done()
        return True

    # ── Motion: joint space ───────────────────────────────────────────────────

    def move_to_joint_goal(
        self,
        joint_names:  list[str],
        joint_values: list[float],
        plan_only:    bool = False,
    ) -> bool:
        """
        Plan and execute a joint-space goal via MoveGroup.

        Parameters
        ----------
        joint_names  : list of joint name strings
        joint_values : target positions in radians
        plan_only    : if True, only plan without executing

        Returns True if execution succeeded (error_code == 1).
        """
        if not self.move_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("MoveGroup action server not available")
            return False

        goal                                           = MoveGroup.Goal()
        goal.request                                   = MotionPlanRequest()
        goal.request.group_name                        = MOVE_GROUP_NAME
        goal.request.num_planning_attempts             = PLANNING_ATTEMPTS
        goal.request.allowed_planning_time             = PLANNING_TIME
        goal.request.max_velocity_scaling_factor       = VELOCITY_SCALE
        goal.request.max_acceleration_scaling_factor   = ACCEL_SCALE
        goal.planning_options.plan_only                = plan_only

        constraints = Constraints()
        for name, value in zip(joint_names, joint_values):
            jc                 = JointConstraint()
            jc.joint_name      = name
            jc.position        = value
            jc.tolerance_above = JOINT_TOLERANCE
            jc.tolerance_below = JOINT_TOLERANCE
            jc.weight          = 1.0
            constraints.joint_constraints.append(jc)
        goal.request.goal_constraints.append(constraints)

        future = self.move_client.send_goal_async(goal)
        deadline = time.time() + 10.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        goal_handle = future.result()

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Joint goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        deadline = time.time() + 30.0
        while not result_future.done() and time.time() < deadline:
            time.sleep(0.05)
        result = result_future.result()

        if result is None:
            self.get_logger().error("No result received")
            return False

        success = result.result.error_code.val == 1
        if not success:
            self.get_logger().error(
                f"Motion failed — error code: {result.result.error_code.val}"
            )
        return success

    # ── Motion: Cartesian ─────────────────────────────────────────────────────

    def move_to_pose_goal(
        self,
        position:      tuple[float, float, float],
        quaternion:    tuple[float, float, float, float],
        plan_only:     bool  = False,
        pos_tolerance: float = POS_TOLERANCE,
    ) -> bool:
        """
        Plan and execute a Cartesian pose goal via MoveGroup.

        Parameters
        ----------
        position      : (x, y, z) in metres, base_link frame
        quaternion    : (x, y, z, w)
        plan_only     : if True, only plan without executing
        pos_tolerance : position tolerance sphere radius [m].
                        Use a larger value (e.g. 0.02) for via-points like
                        pre-grasp where exact stopping is not required.

        Returns True if execution succeeded (error_code == 1).
        """
        if not self.move_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("MoveGroup action server not available")
            return False

        goal                                           = MoveGroup.Goal()
        goal.request                                   = MotionPlanRequest()
        goal.request.group_name                        = MOVE_GROUP_NAME
        goal.request.num_planning_attempts             = PLANNING_ATTEMPTS
        goal.request.allowed_planning_time             = PLANNING_TIME
        goal.request.max_velocity_scaling_factor       = VELOCITY_SCALE
        goal.request.max_acceleration_scaling_factor   = ACCEL_SCALE
        goal.planning_options.plan_only                = plan_only

        constraints = Constraints()

        # Position constraint
        pos_c                    = PositionConstraint()
        pos_c.header.frame_id    = BASE_FRAME
        pos_c.link_name          = TCP_FRAME
        region                   = SolidPrimitive()
        region.type              = SolidPrimitive.SPHERE
        region.dimensions        = [pos_tolerance]
        target_pose              = Pose()
        target_pose.position     = Point(x=float(position[0]),
                                         y=float(position[1]),
                                         z=float(position[2]))
        target_pose.orientation  = Quaternion(x=float(quaternion[0]),
                                              y=float(quaternion[1]),
                                              z=float(quaternion[2]),
                                              w=float(quaternion[3]))
        pos_c.constraint_region.primitives.append(region)
        pos_c.constraint_region.primitive_poses.append(target_pose)
        pos_c.weight             = 1.0
        constraints.position_constraints.append(pos_c)

        # Orientation constraint
        ori_c                           = OrientationConstraint()
        ori_c.header.frame_id           = BASE_FRAME
        ori_c.link_name                 = TCP_FRAME
        ori_c.orientation               = Quaternion(x=float(quaternion[0]),
                                                     y=float(quaternion[1]),
                                                     z=float(quaternion[2]),
                                                     w=float(quaternion[3]))
        ori_c.absolute_x_axis_tolerance = ORI_TOLERANCE
        ori_c.absolute_y_axis_tolerance = ORI_TOLERANCE
        ori_c.absolute_z_axis_tolerance = ORI_TOLERANCE
        ori_c.weight                    = 1.0
        constraints.orientation_constraints.append(ori_c)

        goal.request.goal_constraints.append(constraints)

        future = self.move_client.send_goal_async(goal)
        deadline = time.time() + 10.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)
        goal_handle = future.result()

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Cartesian goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        deadline = time.time() + 30.0
        while not result_future.done() and time.time() < deadline:
            time.sleep(0.05)
        result = result_future.result()

        if result is None:
            self.get_logger().error("No result received")
            return False

        success = result.result.error_code.val == 1
        if not success:
            self.get_logger().error(
                f"Motion failed — error code: {result.result.error_code.val}"
            )
        return success


    def move_sequence(
        self,
        waypoints:    list[tuple],
        quaternion:   tuple[float, float, float, float],
        blend_radii:  list[float] | None = None,
    ) -> bool:
        """
        Plan and execute a blended sequence of LIN moves via Pilz planner.

        The robot moves smoothly through all waypoints as one continuous
        blended trajectory — no stopping at intermediate points.

        Parameters
        ----------
        waypoints    : list of (x, y, z) positions in base_link frame
        quaternion   : fixed orientation (qx, qy, qz, qw) for all waypoints
        blend_radii  : blend radius [m] per waypoint. 0.0 = stop exactly.
                       Defaults to 0.05m for all but the last (which is 0.0).

        Returns True if execution succeeded.
        """
        if not self.sequence_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("/sequence_move_group action not available")
            return False

        if blend_radii is None:
            blend_radii = [0.05] * (len(waypoints) - 1) + [0.0]

        items = []
        for pos, blend in zip(waypoints, blend_radii):
            # Build pose constraint
            constraints = Constraints()

            pos_c                 = PositionConstraint()
            pos_c.header.frame_id = BASE_FRAME
            pos_c.link_name       = TCP_FRAME
            region                = SolidPrimitive()
            region.type           = SolidPrimitive.SPHERE
            region.dimensions     = [POS_TOLERANCE]
            target_pose           = Pose()
            target_pose.position  = Point(x=float(pos[0]),
                                          y=float(pos[1]),
                                          z=float(pos[2]))
            target_pose.orientation = Quaternion(x=float(quaternion[0]),
                                                 y=float(quaternion[1]),
                                                 z=float(quaternion[2]),
                                                 w=float(quaternion[3]))
            pos_c.constraint_region.primitives.append(region)
            pos_c.constraint_region.primitive_poses.append(target_pose)
            pos_c.weight = 1.0
            constraints.position_constraints.append(pos_c)

            ori_c                           = OrientationConstraint()
            ori_c.header.frame_id           = BASE_FRAME
            ori_c.link_name                 = TCP_FRAME
            ori_c.orientation               = Quaternion(x=float(quaternion[0]),
                                                         y=float(quaternion[1]),
                                                         z=float(quaternion[2]),
                                                         w=float(quaternion[3]))
            ori_c.absolute_x_axis_tolerance = ORI_TOLERANCE
            ori_c.absolute_y_axis_tolerance = ORI_TOLERANCE
            ori_c.absolute_z_axis_tolerance = ORI_TOLERANCE
            ori_c.weight                    = 1.0
            constraints.orientation_constraints.append(ori_c)

            # Build MotionPlanRequest for this waypoint
            req                                      = MotionPlanRequest()
            req.group_name                           = MOVE_GROUP_NAME
            req.num_planning_attempts                = PLANNING_ATTEMPTS
            req.allowed_planning_time                = PLANNING_TIME
            req.max_velocity_scaling_factor          = VELOCITY_SCALE
            req.max_acceleration_scaling_factor      = ACCEL_SCALE
            req.planner_id                           = "LIN"
            req.pipeline_id                          = "pilz_industrial_motion_planner"
            req.goal_constraints.append(constraints)

            item              = MotionSequenceItem()
            item.req          = req
            item.blend_radius = float(blend)
            items.append(item)

        seq_req          = MotionSequenceRequest()
        seq_req.items    = items

        goal             = MoveGroupSequence.Goal()
        goal.request     = seq_req

        future   = self.sequence_client.send_goal_async(goal)
        deadline = time.time() + 10.0
        while not future.done() and time.time() < deadline:
            time.sleep(0.05)

        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("Sequence goal rejected")
            return False

        result_future = goal_handle.get_result_async()
        deadline      = time.time() + 60.0
        while not result_future.done() and time.time() < deadline:
            time.sleep(0.05)

        result = result_future.result()
        if result is None:
            self.get_logger().error("No result from sequence execution")
            return False

        success = result.result.response.error_code.val == 1
        if not success:
            self.get_logger().error(
                f"Sequence failed — error code: "
                f"{result.result.response.error_code.val}")
        return success


# ──────────────────────────────────────────────────────────────────────────────
# Standalone smoke test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Smoke test — mirrors moveitpy_ur_smoketest.py but uses PipelineNode.

    Sequence:
      1. Wait for joint states (confirms driver is running)
      2. Print TCP pose        (confirms TF2 is working)
      3. Open gripper
      4. Move to home position
      5. Close gripper
    """
    rclpy.init()
    node     = PipelineNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    ros_thread = threading.Thread(target=executor.spin, daemon=True)
    ros_thread.start()
    time.sleep(2.0)

    try:
        # ── 1. Wait for connection ─────────────────────────────────────────
        print("Waiting for joint states ...")
        if not node.wait_until_connected(timeout_sec=10.0):
            print("✗ Joint states not arriving — is the driver running?")
            sys.exit(1)
        print(f"✓ Connected — joints: {node.joint_state.name}")

        # ── 2. TCP pose ────────────────────────────────────────────────────
        print("\nReading TCP pose ...")
        T = node.get_tcp_pose_matrix()
        if T is None:
            print("✗ TF not available — is MoveIt running?")
            sys.exit(1)
        print(f"✓ TCP pose (base_link → tool0):")
        print(f"  Translation: {T[:3, 3]}")
        print(f"  Rotation:\n{T[:3, :3]}")

        # ── 3. Open gripper ────────────────────────────────────────────────
        print("\nOpening gripper ...")
        if node.gripper_open():
            print("✓ Gripper opened")
        else:
            print("✗ Gripper open failed — is gripper_service_node running?")

        # ── 4. Move to home ────────────────────────────────────────────────
        print("\nMoving to home position ...")
        ok = node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
        if ok:
            print("✓ Motion succeeded")
        else:
            print("✗ Motion failed")
            sys.exit(1)

        # ── 5. Close gripper ───────────────────────────────────────────────
        print("\nClosing gripper ...")
        if node.gripper_close():
            print("✓ Gripper closed")
        else:
            print("✗ Gripper close failed")

        print("\n✓ Smoke test complete")

    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        executor.shutdown()
        rclpy.shutdown()