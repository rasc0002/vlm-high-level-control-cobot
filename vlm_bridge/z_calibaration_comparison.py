import numpy as np

T1 = np.load("/home/rapha/thesis_ws/calibration/T_ee_cam.npy")
T2 = np.load("/home/rapha/thesis_ws/calibration/T_ee_cam2.npy")

def decompose(T, name):
    dist = np.linalg.norm(T[:3, 3])
    angle = np.degrees(np.arccos((np.trace(T[:3,:3]) - 1) / 2))
    print(f"\n{name}")
    print(f"  Translation : {T[:3,3]}  ({dist*100:.1f} cm)")
    print(f"  Rotation angle (from identity): {angle:.2f}°")
    print(f"  Matrix:\n{T}")

decompose(T1, "T_ee_cam.npy  (v1 - old)")
decompose(T2, "T_ee_cam2.npy (v2 - new)")

diff_t = np.linalg.norm(T1[:3,3] - T2[:3,3])
R_diff = T1[:3,:3].T @ T2[:3,:3]
angle_diff = np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1) / 2, -1, 1)))
print(f"\n=== Difference between calibrations ===")
print(f"  Translation difference : {diff_t*1000:.1f} mm")
print(f"  Rotation difference    : {angle_diff:.2f}°")
