"""
File: vlm_client.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Client for vlm_server.py — builds the connection to the VLM API.

Responsibilities
────────────────
1. Encode image and send command to the VLM server via HTTP POST /parse.
2. Receive task list JSON from the VLM server.
3. Back-project each task's bbox center to 3D using depth image + camera K.
4. Transform 3D point from camera frame to base frame via T_base_cam.
5. Return enriched task list with pick_position_base for each task.

Output per task::

    {
        "action":             "pick_and_place",
        "object":             "red cylinder",
        "bbox":               [x1, y1, x2, y2],
        "confidence":         0.92,
        "target":             "red bin",
        "pick_position_cam":  [X, Y, Z],   # metres, camera frame
        "pick_position_base": [X, Y, Z],   # metres, base_link frame
    }

Dependencies::

    pip install requests numpy opencv-contrib-python
"""

from __future__ import annotations

import base64
import logging
import pathlib
import sys

import cv2
import numpy as np
import requests

log = logging.getLogger("vlm_client")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_SERVER_URL = "http://127.0.0.1:5000"
REQUEST_TIMEOUT = 120    # [s] — inference can take 30–60 s
DEPTH_SCALE = 0.001      # RealSense D435: depth units → metres (1 unit = 1 mm)
DEPTH_PATCH_SIZE = 5     # median depth over NxN patch around bbox center [px]
MIN_DEPTH = 0.05         # [m] minimum plausible depth value
MAX_DEPTH = 2.00         # [m] maximum plausible depth value

# ──────────────────────────────────────────────────────────────────────────────
# Image encoding
# ──────────────────────────────────────────────────────────────────────────────


def encode_image(bgr_image: np.ndarray, quality: int = 90) -> str:
    """Encode a BGR numpy image to a base64 JPEG string.

    :param bgr_image: BGR image array of shape ``(H, W, 3)`` uint8.
    :param quality: JPEG compression quality (0-100). Higher values preserve
        subtle shading and fine features (important for the Stage-2
        inspection path where small defects can be lost to compression).
        Defaults to 90 to keep the Stage-1 parse bandwidth unchanged.
    :returns: Base64-encoded JPEG string.
    :rtype: str
    :raises ValueError: If OpenCV fails to encode the image.
    """
    success, buf = cv2.imencode(
        ".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    if not success:
        raise ValueError("Failed to encode image to JPEG")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ──────────────────────────────────────────────────────────────────────────────
# Depth back-projection
# ──────────────────────────────────────────────────────────────────────────────


def backproject_depth_to_base_z(
    depth_image: np.ndarray,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    depth_scale: float = DEPTH_SCALE,
    min_depth: float = MIN_DEPTH,
    max_depth: float = MAX_DEPTH,
) -> np.ndarray:
    """Back-project every valid depth pixel to base frame.

    Returns a Z-map (height above base origin) as a float32 array of shape
    ``(H, W)``. Invalid or out-of-range pixels are set to NaN.

    :param depth_image: Aligned depth image ``(H, W)`` uint16 in mm.
    :param K: 3x3 camera intrinsics matrix.
    :param T_base_cam: 4x4 homogeneous transform camera → base_link.
    :param depth_scale: Scale factor from depth units to metres.
    :param min_depth: Minimum plausible depth in metres.
    :param max_depth: Maximum plausible depth in metres.
    :returns: Float32 array of shape ``(H, W)`` with Z values in base frame.
    :rtype: np.ndarray
    """
    h, w = depth_image.shape
    Z_base = np.full((h, w), np.nan, dtype=np.float32)

    depth_m = depth_image.astype(np.float32) * depth_scale
    valid = (depth_m > min_depth) & (depth_m < max_depth)
    if not np.any(valid):
        return Z_base

    fx, fy = K[0, 0], K[1, 1]
    ppx, ppy = K[0, 2], K[1, 2]

    ys, xs = np.where(valid)
    Z = depth_m[ys, xs]
    X = (xs - ppx) * Z / fx
    Y = (ys - ppy) * Z / fy

    P_cam = np.stack([X, Y, Z, np.ones_like(Z)], axis=1)  # (N, 4)
    P_base = (T_base_cam @ P_cam.T).T                      # (N, 4)

    Z_base[ys, xs] = P_base[:, 2]
    return Z_base


def find_top_face(
    bbox: list,
    depth_image: np.ndarray,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    depth_scale: float = DEPTH_SCALE,
    min_depth_m: float = MIN_DEPTH,
    max_depth_m: float = MAX_DEPTH,
    top_threshold_m: float = 0.005,
    z_patch: int = 5,
) -> tuple[tuple | None, float | None, list | None]:
    """Find the pick point on a cylinder by locating its highest surface.

    Back-projects all bbox pixels to base frame and identifies the top face
    as the cluster of pixels closest to the maximum Z value.

    Steps:

    1. Back-project all valid depth pixels in the bbox to base frame.
    2. Find the 95th-percentile Z in base frame — robust top surface estimate.
    3. Keep pixels within *top_threshold_m* of that max Z.
    4. Return their image centroid ``(cx, cy)`` and median depth.

    :param bbox: Bounding box as ``[x1, y1, x2, y2]`` in pixels.
    :param depth_image: Aligned depth image ``(H, W)`` uint16 in mm.
    :param K: 3x3 camera intrinsics matrix.
    :param T_base_cam: 4x4 transform camera → base_link.
    :param depth_scale: mm → metres conversion factor.
    :param min_depth_m: Minimum plausible depth in metres.
    :param max_depth_m: Maximum plausible depth in metres.
    :param top_threshold_m: Z tolerance for top-face cluster in metres.
    :param z_patch: Half-size of depth patch for final Z sampling in pixels.
    :returns: Tuple of ``((cx, cy), depth_m, top_face_bbox)`` where each
        element is None if no valid top face was found.
    :rtype: tuple[tuple | None, float | None, list | None]
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h, w = depth_image.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)

    if x2 <= x1 or y2 <= y1:
        return None, None, None

    patch = depth_image[y1:y2, x1:x2].astype(np.float32) * depth_scale
    valid = (patch > min_depth_m) & (patch < max_depth_m)

    if not np.any(valid):
        return None, None, None

    # ── Step 1: back-project bbox region to base frame ────────────────────
    depth_patch_full = np.zeros(depth_image.shape, dtype=depth_image.dtype)
    depth_patch_full[y1:y2, x1:x2] = depth_image[y1:y2, x1:x2]

    Z_map = backproject_depth_to_base_z(depth_patch_full, K, T_base_cam)

    ys_rel, xs_rel = np.where(valid)
    xs_img = xs_rel + x1
    ys_img = ys_rel + y1

    Z_base = Z_map[ys_img, xs_img]

    # Filter out NaN values marked invalid by backproject_depth_to_base_z.
    nan_mask = ~np.isnan(Z_base)
    xs_img = xs_img[nan_mask]
    ys_img = ys_img[nan_mask]
    Z_base = Z_base[nan_mask]

    if len(Z_base) == 0:
        return None, None, None

    # ── Step 2: top face = 95th-percentile Z (robust against noise) ──────
    max_z = float(np.percentile(Z_base, 90))
    top_mask = Z_base >= (max_z - top_threshold_m)

    # ── Step 3: centroid of top-face pixels + tight bbox ─────────────────
    cx = int(np.median(xs_img[top_mask]))
    cy = int(np.median(ys_img[top_mask]))

    # Tight bbox around top-face pixels — used by validator for size check.
    top_face_bbox = [
        int(xs_img[top_mask].min()),
        int(ys_img[top_mask].min()),
        int(xs_img[top_mask].max()),
        int(ys_img[top_mask].max()),
    ]

    # ── Step 4: depth from small patch at centroid ────────────────────────
    px0 = max(0, cx - z_patch)
    px1 = min(w, cx + z_patch + 1)
    py0 = max(0, cy - z_patch)
    py1 = min(h, cy + z_patch + 1)

    patch_z = depth_image[py0:py1, px0:px1].astype(np.float32) * depth_scale
    pvalid = (patch_z > min_depth_m) & (patch_z < max_depth_m)

    if not np.any(pvalid):
        return None, None, None

    depth_m = float(np.median(patch_z[pvalid]))
    return (cx, cy), depth_m, top_face_bbox


def sample_depth(
    depth_image: np.ndarray,
    cx: int,
    cy: int,
    patch: int = DEPTH_PATCH_SIZE,
) -> float | None:
    """Sample depth at ``(cx, cy)`` using a median patch to reduce noise.

    Depth image is uint16 in mm (RealSense D435 default).

    :param depth_image: Aligned depth image ``(H, W)`` uint16 in mm.
    :param cx: Pixel column of the sample point.
    :param cy: Pixel row of the sample point.
    :param patch: Side length of the median patch in pixels.
    :returns: Depth in metres, or None if no valid depth found.
    :rtype: float | None
    """
    h, w = depth_image.shape[:2]
    half = patch // 2

    x0 = max(0, cx - half)
    x1 = min(w, cx + half + 1)
    y0 = max(0, cy - half)
    y1 = min(h, cy + half + 1)

    patch_vals = depth_image[y0:y1, x0:x1].astype(np.float32) * DEPTH_SCALE
    valid = patch_vals[(patch_vals > MIN_DEPTH) & (patch_vals < MAX_DEPTH)]
    if valid.size == 0:
        return None

    return float(np.median(valid))


def backproject_to_camera(
    cx: int,
    cy: int,
    depth_m: float,
    K: np.ndarray,
) -> np.ndarray:
    """Back-project pixel ``(cx, cy)`` at known depth to 3D camera frame.

    :param cx: Pixel column.
    :param cy: Pixel row.
    :param depth_m: Depth in metres.
    :param K: 3x3 camera intrinsics matrix ``[[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]]``.
    :returns: Array of shape ``(3,)`` — ``[X, Y, Z]`` in camera frame in metres.
    :rtype: np.ndarray
    """
    fx, fy = K[0, 0], K[1, 1]
    ppx, ppy = K[0, 2], K[1, 2]

    X = (cx - ppx) * depth_m / fx
    Y = (cy - ppy) * depth_m / fy
    Z = depth_m

    return np.array([X, Y, Z], dtype=np.float64)


def camera_to_base(P_cam: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """Transform a 3D point from camera frame to base frame.

    :param P_cam: Point in camera frame, shape ``(3,)``.
    :param T_base_cam: 4x4 homogeneous transform camera → base_link.
    :returns: Point in base_link frame, shape ``(3,)`` in metres.
    :rtype: np.ndarray
    """
    P_h = np.array([P_cam[0], P_cam[1], P_cam[2], 1.0])
    P_base_h = T_base_cam @ P_h
    return P_base_h[:3]


# ──────────────────────────────────────────────────────────────────────────────
# Main client function
# ──────────────────────────────────────────────────────────────────────────────


def parse_command(
    bgr_image: np.ndarray,
    depth_image: np.ndarray,
    command: str,
    K: np.ndarray,
    T_base_cam: np.ndarray,
    server_url: str = DEFAULT_SERVER_URL,
) -> dict:
    """Send image and command to the VLM server and return an enriched task list.

    :param bgr_image: Color image from camera, shape ``(H, W, 3)`` uint8 BGR.
    :param depth_image: Aligned depth image, shape ``(H, W)`` uint16 in mm.
    :param command: Natural language command string.
    :param K: 3x3 camera intrinsics matrix.
    :param T_base_cam: 4x4 homogeneous transform camera → base_link,
        computed as ``T_base_ee @ T_ee_cam`` at capture time.
    :param server_url: URL of the running vlm_server.py instance.
    :returns: Dict with keys ``success`` (bool), ``tasks`` (list of enriched
        task dicts with ``pick_position_base`` added), ``error`` (str or None),
        and ``raw_response`` (full VLM text output for logging).
    :rtype: dict
    """
    # ── 1. Encode image ───────────────────────────────────────────────────
    try:
        b64 = encode_image(bgr_image)
    except Exception as e:
        return {
            "success": False,
            "tasks": [],
            "error": f"Image encoding failed: {e}",
            "raw_response": "",
        }

    # ── 2. Send request to VLM server ────────────────────────────────────
    log.info(f"Sending request to VLM server: '{command}'")
    try:
        response = requests.post(
            f"{server_url}/parse",
            json={"image": b64, "command": command},
            timeout=REQUEST_TIMEOUT,
        )
        result = response.json()
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "tasks": [],
            "raw_response": "",
            "error": (
                f"Cannot connect to VLM server at {server_url}. "
                "Is vlm_server.py running?"
            ),
        }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "tasks": [],
            "raw_response": "",
            "error": f"VLM server timed out after {REQUEST_TIMEOUT}s",
        }
    except Exception as e:
        return {"success": False, "tasks": [], "raw_response": "", "error": str(e)}

    if not result.get("success") and not result.get("tasks"):
        return result

    # ── 3. Back-project each task's bbox to 3D ───────────────────────────
    h, w = bgr_image.shape[:2]
    enriched_tasks: list[dict] = []
    skipped = 0

    for task in result.get("tasks", []):
        bbox = task.get("bbox", [])
        if len(bbox) != 4:
            log.warning(f"Skipping task with invalid bbox: {bbox}")
            skipped += 1
            continue

        # Clamp bbox to image bounds.
        x1 = max(0, min(int(bbox[0]), w - 1))
        y1 = max(0, min(int(bbox[1]), h - 1))
        x2 = max(0, min(int(bbox[2]), w - 1))
        y2 = max(0, min(int(bbox[3]), h - 1))
        task["bbox"] = [x1, y1, x2, y2]

        (cx, cy), depth_m, top_face_bbox = find_top_face(
            [x1, y1, x2, y2], depth_image, K, T_base_cam
        )
        if cx is None:
            log.warning(f"No valid top face for '{task.get('object')}' — skipping")
            task["pick_position_cam"] = None
            task["pick_position_base"] = None
            task["depth_valid"] = False
            task["top_face_bbox"] = None
            enriched_tasks.append(task)
            continue

        P_cam = backproject_to_camera(cx, cy, depth_m, K)
        P_base = camera_to_base(P_cam, T_base_cam)

        task["pick_position_cam"] = P_cam.tolist()
        task["pick_position_base"] = P_base.tolist()
        task["depth_valid"] = True
        task["top_face_bbox"] = top_face_bbox

        log.info(
            f"Task '{task.get('object')}': "
            f"bbox={[x1, y1, x2, y2]} "
            f"depth={depth_m:.3f}m "
            f"base=[{P_base[0]:.3f}, {P_base[1]:.3f}, {P_base[2]:.3f}]"
        )
        enriched_tasks.append(task)

    result["tasks"] = enriched_tasks
    if skipped > 0:
        result["error"] = (
            (result.get("error") or "")
            + f" {skipped} task(s) skipped due to invalid bbox."
        )

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Stage-2 inspection (Task 2, two-stage)
# ──────────────────────────────────────────────────────────────────────────────


def inspect_cylinder(
    bgr_image: np.ndarray,
    server_url: str = DEFAULT_SERVER_URL,
    jpeg_quality: int = 95,
) -> dict:
    """Send a cropped + upscaled cylinder image to the VLM /inspect endpoint.

    Stage-2 call for Task 2 two-stage inspection. The caller is expected to
    have cropped the cylinder from the full scene with some padding and
    upscaled the crop so the model has enough effective resolution to see
    fine-grained defects (cam, hole, d_shape, missing_top_arc, groove,
    wrong_color).

    :param bgr_image: Cropped cylinder image as BGR numpy array.
    :param server_url: Base URL of the VLM HTTP server (e.g. ``http://127.0.0.1:5002``).
    :param jpeg_quality: JPEG encoding quality for the inspection payload.
        Higher values (95-98) preserve subtle shading and small features
        that matter for ``cam`` and ``wrong_color`` detection.
    :returns: Dict with keys ``success`` (bool), ``condition`` ("good" | "defective"),
        ``defect_type`` (one of the six labels or None/"unknown"),
        ``confidence`` (float), ``checks`` (per-defect booleans), ``error``
        (str or None), and ``raw_response`` (full model output string).
    :rtype: dict
    """
    try:
        b64 = encode_image(bgr_image, quality=jpeg_quality)
    except Exception as e:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": f"Image encoding failed: {e}",
            "raw_response": "",
        }

    log.info(
        f"Inspect: sending crop {bgr_image.shape} (q{jpeg_quality}) "
        f"to {server_url}/inspect"
    )
    try:
        response = requests.post(
            f"{server_url}/inspect",
            json={"image": b64},
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": f"Cannot connect to VLM server at {server_url}",
            "raw_response": "",
        }
    except requests.exceptions.Timeout:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": f"Inspect request timed out after {REQUEST_TIMEOUT}s",
            "raw_response": "",
        }
    except Exception as e:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": str(e),
            "raw_response": "",
        }

    try:
        result = response.json()
    except Exception as e:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": f"Invalid JSON from server: {e}",
            "raw_response": "",
        }

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────────────────────────────────────


def check_server(server_url: str = DEFAULT_SERVER_URL) -> bool:
    """Return True if the VLM server is up and the model is loaded.

    :param server_url: Base URL of the server, e.g. ``http://127.0.0.1:5000``.
    :rtype: bool
    """
    try:
        r = requests.get(f"{server_url}/health", timeout=5)
        return r.json().get("status") == "ok"
    except Exception:
        return False


# ──────────────────────────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Sends a real image from the D435 to the VLM server.
    #
    # Prerequisites:
    #   Terminal 1: python3 vlm_server.py   (VLM server running)
    #   Terminal 2: python3 vlm_client.py   (this test)
    #
    # No ROS 2 needed — T_base_cam is identity so positions are in camera frame.

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
    )

    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from camera import RealSenseCamera  # noqa: PLC0415

    print("Checking VLM server ...")
    if not check_server():
        print("✗ VLM server not available. Start vlm_server.py first.")
        sys.exit(1)
    print("✓ VLM server ready\n")

    print("Capturing image from D435 ...")
    cam = RealSenseCamera()
    color, depth = cam.capture()
    K = cam.K
    cam.stop()
    print(f"✓ Image captured: {color.shape}, depth: {depth.shape}\n")

    T_base_cam = np.eye(4)
    command = "sort all objects by color into their matching container"
    print(f"Command: '{command}'\n")

    result = parse_command(color, depth, command, K, T_base_cam)

    print(f"Success: {result['success']}")
    if result.get("error"):
        print(f"Error/warning: {result['error']}")

    print(f"\nTasks ({len(result['tasks'])}):") 
    for i, task in enumerate(result["tasks"]):
        print(f"\n  Task {i + 1}:")
        print(f"    Object    : {task.get('object')}")
        print(f"    BBox      : {task.get('bbox')}")
        print(f"    Confidence: {task.get('confidence')}")
        print(f"    Target    : {task.get('target')}")
        pos = task.get("pick_position_base")
        if pos:
            print(f"    Pick pos  : x={pos[0]:.3f} y={pos[1]:.3f} z={pos[2]:.3f} [m]")
        else:
            print("    Pick pos  : no valid depth")

    print(f"\nRaw VLM response:\n{result.get('raw_response', '')[:500]}")