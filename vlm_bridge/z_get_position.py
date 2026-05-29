import sys, pathlib, threading, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))

from pipeline_node import PipelineNode
import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.executors import MultiThreadedExecutor

rclpy.init()
node = PipelineNode()
executor = MultiThreadedExecutor()
executor.add_node(node)
ros_thread = threading.Thread(target=executor.spin, daemon=True)
ros_thread.start()

time.sleep(2.0)   # let TF2 buffer fill

# TCP pose
T = node.get_tcp_pose_matrix()
if T is None:
    print("Could not read TCP pose — is the driver running and pendant Play pressed?")
else:
    print("Position (x, y, z):", T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # [qx, qy, qz, qw]
    print("Quaternion (qx, qy, qz, qw):", q)

# Joint values
js = node.joint_state
if js is None:
    print("Could not read joint positions")
else:
    from pipeline_node import HOME_JOINT_NAMES
    # Extract values in the correct order
    name_to_val = dict(zip(js.name, js.position))
    joints = [name_to_val.get(n, 0.0) for n in HOME_JOINT_NAMES]
    print("\nJoint positions:")
    for name, val in zip(HOME_JOINT_NAMES, joints):
        print(f"  {name}: {val:.6f}")
    print("\nHOME_JOINT_VALUES =", [round(v, 6) for v in joints])

executor.shutdown()
rclpy.shutdown()