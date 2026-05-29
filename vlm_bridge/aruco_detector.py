"""
File: aruco_detector.py
Author: Raphael Schmidt
Date: 2026-03-01
─────────────────
Handles all ArUco / ChArUco detection for the thesis pipeline.

Two responsibilities:
  1. ChArUco 7×5 board (4×4 dict)
       → Used for hand-eye calibration only.
       → Returns board pose (rvec, tvec) in camera frame.

  2. ArUco markers IDs 30-32 (4×4 dict)
       → Used for container position detection.
       → Returns {id: T_cam_marker} as 4×4 homogeneous transforms.

Coordinate convention:
  - All poses returned as 4×4 numpy float64 homogeneous transforms.
  - Frame: camera optical frame (Z forward, X right, Y down).
  - Caller is responsible for T_base_cam @ T_cam_marker to get base frame.

Dependencies:
  pip install opencv-contrib-python numpy
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Board / dictionary configuration
# ──────────────────────────────────────────────────────────────────────────────

# Shared 4×4 ArUco dictionary (covers IDs 0-49)
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# ChArUco board parameters — must match your physical board exactly
CHARUCO_SQUARES_X: int = 7          # columns of chessboard squares
CHARUCO_SQUARES_Y: int = 5          # rows of chessboard squares
CHARUCO_SQUARE_LEN: float = 0.025   # [m] size of one chessboard square
CHARUCO_MARKER_LEN: float = 0.018   # [m] size of the ArUco marker inside a square

# Container marker IDs
CONTAINER_IDS: set[int] = {30, 31, 32}

# Physical side length of printed container markers — measure and update
CONTAINER_MARKER_LEN: float = 0.039  # [m]


# ──────────────────────────────────────────────────────────────────────────────
# Board construction
# ──────────────────────────────────────────────────────────────────────────────

def _make_charuco_board() -> cv2.aruco.CharucoBoard:
    """Build the ChArUco board object used for detection.

    Marker IDs are assigned automatically by OpenCV starting from 0.

    :returns: Configured ChArUco board matching the physical board dimensions.
    :rtype: cv2.aruco.CharucoBoard
    """
    return cv2.aruco.CharucoBoard(
        (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
        CHARUCO_SQUARE_LEN,
        CHARUCO_MARKER_LEN,
        ARUCO_DICT,
    )


CHARUCO_BOARD = _make_charuco_board()


# ──────────────────────────────────────────────────────────────────────────────
# Result dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CharucoPoseResult:
    """Result from a single ChArUco board detection."""

    success: bool
    T_cam_board: np.ndarray | None = None      # 4×4 homogeneous, camera→board
    rvec: np.ndarray | None = None             # (3,) Rodrigues rotation
    tvec: np.ndarray | None = None             # (3,) translation [m]
    num_corners_used: int = 0
    annotated_image: np.ndarray | None = None  # BGR image with overlays


@dataclass
class ContainerDetectionResult:
    """Result from container ArUco marker detection."""

    # Map: marker_id → 4×4 T_cam_marker (homogeneous transform)
    poses: dict[int, np.ndarray] = field(default_factory=dict)
    # Map: marker_id → (rvec, tvec) raw OpenCV output
    raw: dict[int, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    detected_ids: list[int] = field(default_factory=list)
    missing_ids: list[int] = field(default_factory=list)
    annotated_image: np.ndarray | None = None


# ──────────────────────────────────────────────────────────────────────────────
# Utility: Rodrigues → 4×4 homogeneous transform
# ──────────────────────────────────────────────────────────────────────────────

def _rvec_tvec_to_T(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Convert OpenCV rvec + tvec to a 4×4 homogeneous transform.

    :param rvec: Rodrigues rotation vector (3,).
    :type rvec: np.ndarray
    :param tvec: Translation vector (3,) in metres.
    :type tvec: np.ndarray
    :returns: 4×4 homogeneous transform as float64.
    :rtype: np.ndarray
    """
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    return T


# ──────────────────────────────────────────────────────────────────────────────
# Main detector class
# ──────────────────────────────────────────────────────────────────────────────

class ArucoDetector:
    """Unified detector for ChArUco calibration board and container ArUco markers.

    Parameters
    ----------
    camera_matrix : np.ndarray
        3×3 camera intrinsic matrix K.
    dist_coeffs : np.ndarray
        Distortion coefficients (4, 5, 8, or 12 elements).
    min_charuco_corners : int
        Minimum detected ChArUco corners to attempt pose estimation.
        Recommended: ≥ 6.

    Usage
    -----
        detector = ArucoDetector(K, dist)

        # Calibration image
        result = detector.detect_charuco(bgr_image)
        if result.success:
            T = result.T_cam_board   # 4×4

        # Container scan
        result = detector.detect_containers(bgr_image)
        for marker_id, T in result.poses.items():
            print(f"Container {marker_id}: {T}")
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: np.ndarray,
        min_charuco_corners: int = 6,
    ) -> None:
        self.K = np.asarray(camera_matrix, dtype=np.float64)
        self.dist = np.asarray(dist_coeffs, dtype=np.float64)
        self.min_corners = min_charuco_corners

        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

        self._marker_detector = cv2.aruco.ArucoDetector(ARUCO_DICT, params)
        self._charuco_detector = cv2.aruco.CharucoDetector(CHARUCO_BOARD)

    # ── ChArUco ───────────────────────────────────────────────────────────────

    def detect_charuco(
        self,
        bgr_image: np.ndarray,
        annotate: bool = True,
    ) -> CharucoPoseResult:
        """Detect the ChArUco board and estimate its pose in the camera frame.

        Returns CharucoPoseResult. Check .success before using .T_cam_board.
        T_cam_board transforms points FROM board frame TO camera frame.

        :param bgr_image: Input BGR image from the camera.
        :type bgr_image: np.ndarray
        :param annotate: If True, draw axes and board outline on a copy of the image.
        :type annotate: bool
        :returns: Detection result including pose and optional annotated image.
        :rtype: CharucoPoseResult
        """
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        annotated = bgr_image.copy() if annotate else None

        # Detect board — handles marker detection internally in OpenCV 4.7+
        charuco_corners, charuco_ids, _, _ = self._charuco_detector.detectBoard(gray)

        if charuco_ids is None or len(charuco_ids) < self.min_corners:
            n = 0 if charuco_ids is None else len(charuco_ids)
            return CharucoPoseResult(
                success=False,
                num_corners_used=n,
                annotated_image=annotated,
            )

        # Estimate board pose using matchImagePoints + solvePnP (OpenCV 4.7+)
        obj_points, img_points = CHARUCO_BOARD.matchImagePoints(
            charuco_corners, charuco_ids
        )

        if obj_points is None or len(obj_points) < self.min_corners:
            return CharucoPoseResult(
                success=False,
                num_corners_used=len(charuco_ids),
                annotated_image=annotated,
            )

        ok, rvec, tvec = cv2.solvePnP(
            obj_points, img_points, self.K, self.dist,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok:
            return CharucoPoseResult(
                success=False,
                num_corners_used=len(charuco_ids),
                annotated_image=annotated,
            )

        if annotate:
            cv2.drawFrameAxes(
                annotated, self.K, self.dist, rvec, tvec,
                length=CHARUCO_SQUARE_LEN * 2,
            )
            self._draw_board_outline(annotated, rvec, tvec)

        T = _rvec_tvec_to_T(rvec, tvec)

        return CharucoPoseResult(
            success=True,
            T_cam_board=T,
            rvec=rvec,
            tvec=tvec,
            num_corners_used=len(charuco_ids),
            annotated_image=annotated,
        )

    def _draw_board_outline(
        self,
        image: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
    ) -> None:
        """Project and draw a yellow outline around the detected ChArUco board.

        :param image: BGR image to draw on (modified in-place).
        :type image: np.ndarray
        :param rvec: Board rotation vector.
        :type rvec: np.ndarray
        :param tvec: Board translation vector.
        :type tvec: np.ndarray
        """
        board_corners_3d = np.array([
            [0, 0, 0],
            [CHARUCO_SQUARES_X * CHARUCO_SQUARE_LEN, 0, 0],
            [CHARUCO_SQUARES_X * CHARUCO_SQUARE_LEN, CHARUCO_SQUARES_Y * CHARUCO_SQUARE_LEN, 0],
            [0, CHARUCO_SQUARES_Y * CHARUCO_SQUARE_LEN, 0],
        ], dtype=np.float32)

        projected, _ = cv2.projectPoints(
            board_corners_3d, rvec, tvec, self.K, self.dist
        )
        pts = projected.reshape(-1, 2).astype(int)
        for i in range(4):
            cv2.line(image, tuple(pts[i]), tuple(pts[(i + 1) % 4]), (0, 255, 255), 2)

    # ── Container ArUco ───────────────────────────────────────────────────────

    def detect_containers(
        self,
        bgr_image: np.ndarray,
        annotate: bool = True,
    ) -> ContainerDetectionResult:
        """Detect ArUco container markers (IDs 30, 31, 32) and estimate their poses.

        Returns ContainerDetectionResult with:
          .poses       → {id: T_cam_marker}  (4×4 homogeneous transforms)
          .raw         → {id: (rvec, tvec)}
          .detected_ids / .missing_ids
          .annotated_image

        T_cam_marker: marker frame origin = centre of printed marker,
        Z axis pointing out of the marker surface toward the camera.

        :param bgr_image: Input BGR image from the camera.
        :type bgr_image: np.ndarray
        :param annotate: If True, draw axes and ID labels on a copy of the image.
        :type annotate: bool
        :returns: Detection result with poses and optional annotated image.
        :rtype: ContainerDetectionResult
        """
        gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
        annotated = bgr_image.copy() if annotate else None

        corners_all, ids_all, _ = self._marker_detector.detectMarkers(gray)

        result = ContainerDetectionResult(
            missing_ids=list(CONTAINER_IDS),
            annotated_image=annotated,
        )

        if ids_all is None or len(ids_all) == 0:
            return result

        # Filter to container IDs only
        container_corners = []
        container_ids = []
        for i, marker_id in enumerate(ids_all.flatten()):
            if marker_id in CONTAINER_IDS:
                container_corners.append(corners_all[i])
                container_ids.append(marker_id)

        if not container_ids:
            return result

        # Estimate pose per marker using solvePnP (OpenCV 4.7+)
        half = CONTAINER_MARKER_LEN / 2
        obj_points = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0],
        ], dtype=np.float32)

        rvecs, tvecs = [], []
        for corner in container_corners:
            _, rvec, tvec = cv2.solvePnP(
                obj_points, corner, self.K, self.dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )
            rvecs.append(rvec)
            tvecs.append(tvec)

        for i, marker_id in enumerate(container_ids):
            rvec = rvecs[i]
            tvec = tvecs[i]
            T = _rvec_tvec_to_T(rvec, tvec)

            result.poses[marker_id] = T
            result.raw[marker_id] = (rvec, tvec)
            result.detected_ids.append(marker_id)

            if annotate:
                cv2.drawFrameAxes(
                    annotated, self.K, self.dist, rvec, tvec,
                    length=CONTAINER_MARKER_LEN * 0.8,
                )

        if annotate and container_corners:
            ids_arr = np.array(container_ids).reshape(-1, 1)
            cv2.aruco.drawDetectedMarkers(annotated, container_corners, ids_arr)
            for marker_id, (_, tvec) in result.raw.items():
                dist_m = float(np.linalg.norm(tvec))
                corner = container_corners[container_ids.index(marker_id)][0]
                cx = int(corner[:, 0].mean())
                cy = int(corner[:, 1].mean()) - 15
                cv2.putText(
                    annotated,
                    f"ID {marker_id}  {dist_m:.3f}m",
                    (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

        result.missing_ids = [i for i in CONTAINER_IDS if i not in result.detected_ids]
        return result


# ──────────────────────────────────────────────────────────────────────────────
# Standalone smoke test
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run a smoke test using a live RealSense D435 frame.

    Requires camera.py to be importable in the same environment.

    Usage:
        python aruco_detector.py
    """
    import sys
    import matplotlib.pyplot as plt
    from camera import RealSenseCamera

    # ── Connect and load intrinsics ───────────────────────────────────────────
    print("Connecting to RealSense D435 ...")
    try:
        cam = RealSenseCamera()
        K = cam.K
        dist = cam.dist
        print(
            f"  Intrinsics: fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  "
            f"cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}"
        )
    except Exception as e:
        print(f"Camera error: {e}")
        sys.exit(1)

    detector = ArucoDetector(K, dist)

    # ── Capture and detect ────────────────────────────────────────────────────
    print("Capturing frame ...")
    try:
        color, depth = cam.capture()

        # Run containers first, then ChArUco on top of the same annotated image
        containers = detector.detect_containers(color)
        charuco = detector.detect_charuco(containers.annotated_image)
        display = charuco.annotated_image

        # ── ChArUco result ────────────────────────────────────────────────────
        print("\n── ChArUco Detection ──────────────────────────────────────")
        if charuco.success:
            print(f"  ✓ Board detected  ({charuco.num_corners_used} corners)")
            print(f"  Translation (cam frame): {charuco.T_cam_board[:3, 3]}")
        else:
            print(
                f"  ✗ Board not detected ({charuco.num_corners_used} corners found)\n"
                "    → Check: board fully visible? Good lighting? "
                "CHARUCO_SQUARE_LEN and CHARUCO_MARKER_LEN match physical board?"
            )

        # ── Container result ──────────────────────────────────────────────────
        print("\n── Container Detection (IDs 30-32) ────────────────────────")
        if containers.detected_ids:
            for mid, T in containers.poses.items():
                t = T[:3, 3]
                print(f"  ✓ Container {mid}: x={t[0]:.3f}  y={t[1]:.3f}  z={t[2]:.3f} m")
        else:
            print("  ✗ No container markers detected")
        if containers.missing_ids:
            print(f"  Missing IDs: {containers.missing_ids}")

        # ── Show result ───────────────────────────────────────────────────────
        if display is not None:
            display_rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(10, 7))
            plt.imshow(display_rgb)
            plt.axis("off")
            plt.tight_layout()
            plt.show()

    finally:
        cam.stop()


if __name__ == "__main__":
    main()