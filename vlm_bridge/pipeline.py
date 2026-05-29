"""
File: pipeline.py
Author: Raphael Schmidt
Date: 2026-03-15
─────────────────────────────
Full pipeline logic for one execution cycle:
capture → detect containers → VLM → validate → execute tasks

This module owns all robot/camera/VLM logic.
It knows nothing about tkinter — it only calls gui.* methods to push
updates into the UI.

Public entry point:
    make_executor(node, camera, detector, T_ee_cam,
                  vlm_server_stage1, vlm_server_stage2)
    Returns on_execute(command, container_map) callable.
    Inject the GUI reference after PipelineGUI is built:
        on_execute.state["gui"] = gui

    make_status_poll(node, camera, vlm_server_stage1, vlm_server_stage2)
    Returns status_poll() -> {"ros": bool, "vlm": bool, "cam": bool}
"""

from __future__ import annotations

import json
import logging
import pathlib
import sys
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

import cv2
import numpy as np
import requests
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from aruco_detector import ArucoDetector
from image_filter import ImageFilter
from pipeline_node import HOME_JOINT_NAMES, HOME_JOINT_VALUES, HOME_TCP_POSE, PipelineNode
from validator import validate_feasibility, validate_semantic
from vlm_client import check_server, find_top_face, inspect_cylinder
from vlm_client import parse_command as vlm_parse

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Tool-pointing-down quaternion measured at home position on this robot.
GRASP_QUATERNION = (-5.54889264e-01, 8.31923041e-01, -4.88678344e-04, 1.31105275e-03)

# Z-offset for pre-grasp and retract moves above pick/place point [m]
PRE_GRASP_OFFSET_Z = 0.10

# Position tolerance for via-points (pre-grasp, pre-place).
# Robot does not need to stop exactly here — larger zone = smoother motion [m]
PRE_GRASP_ZONE = 0.020

# How far below the cylinder top surface the fingertip should grip [m]
PICK_Z_DESCENT = 0.037

# Offset from ArUco marker center to place target, in marker local frame [m]
# Red arrow = marker X axis, Green arrow = marker Y axis
PLACE_OFFSET_MARKER_X = 0.073
PLACE_OFFSET_MARKER_Y = 0.028

# 4 slot positions per container, as (delta_marker_X, delta_marker_Y) offsets [m]
# Slot 1 = base, Slot 2 = +X, Slot 3 = -Y, Slot 4 = +X -Y
SLOT_OFFSETS: list[tuple[float, float]] = [
    (0.000,  0.000),
    (0.055,  0.000),
    (0.000, -0.055),
    (0.055, -0.055),
]

# Container geometry for image masking — small [m]
CONTAINER_OFFSET_X = 0.100  # marker center → container center along marker X
CONTAINER_SIDE = 0.114       # container square side length

# ── Large container constants (7.8 cm slot pitch) ────────────────────────────
PLACE_OFFSET_MARKER_X_LARGE = 0.079
PLACE_OFFSET_MARKER_Y_LARGE = 0.039
SLOT_OFFSETS_LARGE: list[tuple[float, float]] = [
    (0.000,  0.000),
    (0.078,  0.000),
    (0.000, -0.078),
    (0.078, -0.078),
]

# Container geometry for image masking — large [m]
# Derived from slot layout using the same wall margins as the small container.
CONTAINER_OFFSET_X_LARGE = 0.123  # marker center → container center along marker X
CONTAINER_SIDE_LARGE = 0.160      # container square side length

# Distance from tool0 flange to RG6 fingertip along tool Z [m]
TCP_Z_OFFSET = 0.322

# ── Task 2 (quality control) ─────────────────────────────────────────────────
# Fixed drop pose for defective cylinders in the robot base frame [m].
# When the VLM returns a target containing "reject", the pick-and-place routine
# skips the ArUco-based container logic entirely and uses this pose instead.
REJECT_POSITION_BASE = (-0.35, -0.5, 0.47812629)
REJECT_JOINT_VALUES = [3.806332, -1.68995, 2.037019, -1.921324, -1.571239, 4.191743]

# ── Task 2 — two-stage inspection ────────────────────────────────────────────
# When the GUI toggle "Two-stage inspect" is ON, each cylinder detected by the
# Stage-1 VLM is cropped, upscaled, and re-inspected individually by a
# Stage-2 VLM call. This recovers the effective resolution lost when the
# full scene is processed in one shot, which the single-stage approach
# cannot see fine-grained defects at.
INSPECTION_CROP_PADDING = 0.1   # 10% of bbox size added on each side
INSPECTION_UPSCALE_SIZE = 768    # longest side of the upscaled crop [px]
MAX_INSPECTION_CYLINDERS = 3     # cap on inspection calls per pipeline run

# ── Inspection image-quality tuning ──────────────────────────────────────────
# Applied inside ``_crop_and_upscale`` to sharpen the crop before sending it
# to Stage 2. Helps the VLM pick up low-contrast defects such as "cam" (a
# small raised bump the same colour as the top face). Disable by setting
# INSPECTION_SHARPEN = False if it ever regresses classification accuracy.
INSPECTION_SHARPEN = True
INSPECTION_SHARPEN_AMOUNT = 1.5  # unsharp-mask strength; 0.0 = off, 1.0 = mild
INSPECTION_SHARPEN_RADIUS = 0.8  # gaussian blur radius used by unsharp mask [px]
# JPEG quality for the inspection path only. Higher values preserve subtle
# shading and small features at the cost of more bandwidth to the server.
INSPECTION_JPEG_QUALITY = 95

# ── Task 2 — pick-height override for defective parts ────────────────────────
# The depth camera frequently returns spurious Z values for defective cylinder
# top faces: a hole's bottom instead of its rim, the inside of a d_shape cut,
# a groove's floor, etc. These outlier Z values then fail the validator's
# workspace-height and top-face-size checks, so defective parts get rejected
# during validation instead of at inspection.
#
# When a task is marked defective (either by Stage 2 two-stage inspection or
# by Stage 1's defect_check_enabled path), the measured z is overwritten with
# this fixed height corresponding to the intended grasp height for an intact
# cylinder top face in the base frame [m]. The validator's size check is
# independently skipped for defective parts via ``skip_size_check=True`` on
# the task dict, because the top-face outline itself is distorted and the
# measured pixel area will be off even with a corrected depth.
DEFECT_PICK_Z = 0.035

DEFAULT_VLM_SERVER = "http://127.0.0.1:5000"  # overridden by VLM_SERVER in main.py

# Colour for set_state warning calls
_YEL = "#ffb830"

# ── Run logging ──────────────────────────────────────────────────────────────
# Each pipeline execution writes a JSON to this folder automatically.
# Files survive main.py crashes — collect_results.py reads them later.
RUN_LOG_DIR = pathlib.Path("logs")


def _save_run_log(run_log: dict) -> pathlib.Path | None:
    """Write a run log dict to logs/<timestamp>.json.

    Called from the finally block of _run() so it executes even after errors.
    Returns the path written, or None if saving failed.
    """
    try:
        RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        ts = run_log.get("timestamp", datetime.now().strftime("%Y%m%d_%H%M%S"))
        path = RUN_LOG_DIR / f"run_{ts}.json"
        path.write_text(json.dumps(run_log, indent=2, default=str), encoding="utf-8")
        return path
    except Exception as e:
        logger.error(f"Failed to save run log: {e}")
        return None

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _crop_and_upscale(
    image: np.ndarray,
    bbox: list[int],
    padding_ratio: float = INSPECTION_CROP_PADDING,
    target_size: int = INSPECTION_UPSCALE_SIZE,
    sharpen: bool = INSPECTION_SHARPEN,
) -> np.ndarray:
    """Crop a bbox from an image with padding, upscale, and optionally sharpen.

    Used by the Stage-2 Task 2 inspection path. The full pipeline is:

    1. Expand the bbox by ``padding_ratio`` on each side (0.25 = 25% per side,
       i.e. total bbox ~1.5× larger). Clamp to image bounds.
    2. Upscale so the longest side equals ``target_size`` using Lanczos
       resampling — preserves slightly more high-frequency detail than
       bicubic, which matters for small defects like ``cam``.
    3. (Optional) Apply unsharp mask to boost mid-frequency edges. This is
       the main intervention for low-contrast defects where the defect and
       the top face are the same material/colour (same-colour 3D prints).
       Controlled by ``INSPECTION_SHARPEN`` / ``INSPECTION_SHARPEN_AMOUNT``
       / ``INSPECTION_SHARPEN_RADIUS``.

    A larger padding gives the VLM more context (helps it recognise the
    cylinder outline and top-face shape even if the Stage-1 bbox is tight).
    A larger target_size gives more effective resolution for fine defect
    detection at the cost of more VLM tokens.

    :param image: Source image, BGR numpy array ``(H, W, 3)``.
    :param bbox: Bounding box as ``[x1, y1, x2, y2]`` in pixels.
    :param padding_ratio: Fraction of bbox size to add on each side.
    :param target_size: Longest side of the output image in pixels.
    :param sharpen: Apply unsharp mask after upscaling.
    :returns: Upscaled BGR crop as a numpy array. Aspect ratio preserved.
    :rtype: np.ndarray
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    bw = x2 - x1
    bh = y2 - y1

    # Expand bbox by padding_ratio on each side
    pad_x = int(bw * padding_ratio)
    pad_y = int(bh * padding_ratio)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        # Degenerate bbox — return a black square so the caller's inspect
        # call fails gracefully rather than crashing on an empty array.
        return np.zeros((target_size, target_size, 3), dtype=np.uint8)

    ch, cw = crop.shape[:2]
    scale = target_size / max(ch, cw)
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    # Lanczos gives noticeably sharper upscaled detail than cubic for the
    # small-to-large ratios involved here.
    upscaled = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    if not sharpen or INSPECTION_SHARPEN_AMOUNT <= 0.0:
        return upscaled

    # Unsharp mask: blurred - original, then add weighted difference back.
    # This boosts edge and mid-frequency detail without introducing the
    # halo artifacts of a simple Laplacian-kernel sharpen.
    blurred = cv2.GaussianBlur(
        upscaled,
        ksize=(0, 0),
        sigmaX=INSPECTION_SHARPEN_RADIUS,
    )
    sharpened = cv2.addWeighted(
        upscaled, 1.0 + INSPECTION_SHARPEN_AMOUNT,
        blurred, -INSPECTION_SHARPEN_AMOUNT,
        0,
    )
    return sharpened


def _vote_summary(votes: list[dict]) -> str:
    """Return a short human-readable summary of per-run vote outcomes.

    Used only for GUI log lines when Stage-2 consensus is active.

    :param votes: List of vote dicts with at least a ``condition`` key
        (``"good"`` or ``"defective"``) and ``success``.
    :returns: A string like ``"d:2 g:1 fail:0"``.
    :rtype: str
    """
    good = sum(1 for v in votes if v.get("success") and v.get("condition") == "good")
    defe = sum(1 for v in votes if v.get("success") and v.get("condition") == "defective")
    fail = sum(1 for v in votes if not v.get("success"))
    return f"d:{defe} g:{good} fail:{fail}"


def _inspect_with_consensus(
    crop: np.ndarray,
    server_url: str,
    n_runs: int,
    min_votes: int,
    jpeg_quality: int = INSPECTION_JPEG_QUALITY,
) -> dict:
    """Call /inspect N times on the same crop and vote on the result.

    Used by the Stage-2 Task 2 inspection path. When N=1 this degenerates to
    a single :func:`inspect_cylinder` call. For N>1 the function runs the
    inspection N times, majority-votes on ``condition`` (good / defective),
    and, for a defective verdict, picks the most-commonly-reported
    ``defect_type`` among the defective-voting runs.

    Stage 1 (scene parse) is not affected by this helper — it always runs
    once. Consensus only ever applies to the per-cylinder inspection call,
    which is where voting actually helps (marginal low-contrast defects like
    ``cam`` and ``wrong_color`` often flip between runs; a majority vote
    stabilises the output).

    :param crop: Cropped + upscaled BGR image of ONE cylinder.
    :param server_url: Base URL of the Stage-2 VLM server.
    :param n_runs: Number of inspection calls to make (1 disables consensus).
    :param min_votes: Minimum concurring votes required for a conclusion.
        If neither ``good`` nor ``defective`` reaches this threshold, the
        consensus is marked as a failure (``success=False``).
    :param jpeg_quality: JPEG quality passed through to ``inspect_cylinder``.
    :returns: A result dict compatible with :func:`inspect_cylinder`'s return
        shape, with two extra keys:

        - ``"votes"``: list of per-call outcome dicts
          (``condition``, ``defect_type``, ``confidence``, ``success``).
        - ``"n_runs"``: the number of calls that were made.
    :rtype: dict
    """
    if n_runs <= 1:
        result = inspect_cylinder(
            crop, server_url=server_url, jpeg_quality=jpeg_quality,
        )
        return {
            **result,
            "votes": [
                {
                    "condition": result.get("condition"),
                    "defect_type": result.get("defect_type"),
                    "confidence": result.get("confidence"),
                    "success": result.get("success"),
                }
            ],
            "n_runs": 1,
        }

    votes: list[dict] = []
    raw_snippets: list[str] = []
    for _ in range(n_runs):
        r = inspect_cylinder(
            crop, server_url=server_url, jpeg_quality=jpeg_quality,
        )
        votes.append({
            "condition": r.get("condition"),
            "defect_type": r.get("defect_type"),
            "confidence": r.get("confidence"),
            "success": r.get("success"),
        })
        if r.get("raw_response"):
            raw_snippets.append(r["raw_response"][:200])

    successful = [v for v in votes if v["success"]]
    # If too many calls failed to parse, don't try to vote — let the caller
    # treat this cylinder as an inspection failure.
    if len(successful) < min_votes:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": (
                f"Only {len(successful)}/{n_runs} inspection calls succeeded; "
                f"need {min_votes}"
            ),
            "raw_response": "\n---\n".join(raw_snippets),
            "votes": votes,
            "n_runs": n_runs,
        }

    good_votes = [v for v in successful if v["condition"] == "good"]
    def_votes = [v for v in successful if v["condition"] == "defective"]

    # Condition voting: require ``min_votes`` to agree. Default to "good"
    # when neither side has a majority — matches the user-specified
    # "missed = predicted good" policy from the collector design.
    if len(def_votes) >= min_votes:
        condition = "defective"
        winning_votes = def_votes
    elif len(good_votes) >= min_votes:
        condition = "good"
        winning_votes = good_votes
    else:
        condition = "good"
        winning_votes = good_votes if good_votes else successful

    # Defect-type voting: only meaningful when the winning condition is
    # "defective". Count occurrences among the defective-voting runs, tie
    # break by summed confidence, then alphabetically.
    defect_type = None
    if condition == "defective":
        counts: dict[str, int] = {}
        conf_sum: dict[str, float] = {}
        for v in winning_votes:
            dt = v.get("defect_type") or "unknown"
            counts[dt] = counts.get(dt, 0) + 1
            conf_sum[dt] = conf_sum.get(dt, 0.0) + float(v.get("confidence") or 0.0)
        # Sort: most votes first, then highest confidence, then alphabetical.
        defect_type = sorted(
            counts.keys(),
            key=lambda k: (-counts[k], -conf_sum[k], k),
        )[0]

    # Mean confidence across the winning votes.
    confs = [v.get("confidence") for v in winning_votes if v.get("confidence") is not None]
    mean_conf = float(np.mean(confs)) if confs else 0.0

    return {
        "success": True,
        "condition": condition,
        "defect_type": defect_type,
        "confidence": round(mean_conf, 3),
        "checks": None,  # checks are per-call; not merged
        "top_face_description": None,
        "error": None,
        "raw_response": "\n---\n".join(raw_snippets),
        "votes": votes,
        "n_runs": n_runs,
    }


def _fingertip_to_flange(
    fingertip_pos: list[float],
    quaternion: tuple[float, ...],
) -> tuple[float, ...]:
    """Convert a desired fingertip position to the flange position MoveIt needs.

    Subtracts TCP_Z_OFFSET along the tool Z axis defined by the quaternion.

    :param fingertip_pos: Desired fingertip XYZ position in base frame [m].
    :param quaternion: Tool orientation as (qx, qy, qz, qw).
    :returns: (x, y, z) flange position in base frame.
    :rtype: tuple[float, ...]
    """
    R = Rotation.from_quat(quaternion).as_matrix()
    tool_z = R[:, 2]  # tool Z axis in base frame
    flange = np.array(fingertip_pos) - TCP_Z_OFFSET * tool_z
    return tuple(flange)



def _mask_containers(
    image: np.ndarray,
    K: np.ndarray,
    cam_poses: dict[int, np.ndarray],
    container_size: str = "small",
) -> np.ndarray:
    """Paint black rectangles over container regions in the image before VLM.

    :param image: BGR image to mask.
    :param K: 3×3 camera intrinsic matrix.
    :param cam_poses: Mapping of marker_id → T_cam_marker (4×4) in camera frame,
        as returned by detector.detect_containers().
    :param container_size: ``"small"`` or ``"large"`` — selects the matching
        container geometry constants so every slot is fully masked.
    :returns: Masked copy of the input image.
    :rtype: np.ndarray
    """
    if container_size == "large":
        offset_x = CONTAINER_OFFSET_X_LARGE
        side = CONTAINER_SIDE_LARGE
    else:
        offset_x = CONTAINER_OFFSET_X
        side = CONTAINER_SIDE

    half = side / 2
    out = image.copy()
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    for mid, T_cam_marker in cam_poses.items():
        R = T_cam_marker[:3, :3]
        t = T_cam_marker[:3, 3]
        x_axis = R[:, 0]
        y_axis = R[:, 1]

        center = t + offset_x * x_axis

        corners_3d = [
            center + half * x_axis + half * y_axis,
            center - half * x_axis + half * y_axis,
            center - half * x_axis - half * y_axis,
            center + half * x_axis - half * y_axis,
        ]

        pts: list[list[int]] = []
        valid = True
        for p in corners_3d:
            if p[2] <= 0:
                valid = False
                break
            u = int(fx * p[0] / p[2] + cx)
            v = int(fy * p[1] / p[2] + cy)
            pts.append([u, v])

        if not valid:
            continue

        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(out, [poly], color=(0, 0, 0))
        cu = int(np.mean([p[0] for p in pts]))
        cv_ = int(np.mean([p[1] for p in pts]))
        cv2.putText(out, f"ID{mid}", (cu - 15, cv_),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (80, 80, 80), 1)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Home-position guard
# ──────────────────────────────────────────────────────────────────────────────

_HOME_TOLERANCE = 0.02   # [rad] per joint — slightly looser than JOINT_TOLERANCE
_HOME_TIMEOUT = 10.0     # [s] max wait
_HOME_POLL = 0.05        # [s] poll interval — matches 50ms used everywhere else


def _is_at_home(node: PipelineNode) -> bool:
    """Check if all joints are currently within tolerance of HOME_JOINT_VALUES.

    Non-blocking — reads the most recent /joint_states message and returns
    immediately. Used to skip the initial home move when the robot is
    already at home (e.g. after a previous successful run).

    Uses the same _HOME_TOLERANCE as _wait_for_home so the two checks are
    consistent: if the robot satisfies _is_at_home, _wait_for_home would
    also pass on the very first iteration.

    :param node: Active PipelineNode with a live /joint_states subscription.
    :returns: True if at home, False if not at home or no joint state available.
    :rtype: bool
    """
    js = node.joint_state
    if js is None or not js.name or not js.position:
        return False
    target = dict(zip(HOME_JOINT_NAMES, HOME_JOINT_VALUES))
    current = dict(zip(js.name, js.position))
    try:
        errors = [abs(current[jn] - target[jn]) for jn in HOME_JOINT_NAMES]
    except KeyError:
        return False
    return max(errors) <= _HOME_TOLERANCE


def _wait_for_home(node: PipelineNode, gui: Any) -> bool:
    """Block until all joints are within tolerance of HOME_JOINT_VALUES.

    Called after move_to_joint_goal(HOME) to ensure the robot has physically
    settled before capturing an image. Without this, the capture can happen
    while the robot is still moving because the MoveIt action server returns
    as soon as the trajectory is accepted, not when it completes.

    :param node: Active PipelineNode with a live /joint_states subscription.
    :param gui: Active PipelineGUI — used for log messages only.
    :returns: True if home position confirmed, False on timeout.
    :rtype: bool
    """
    target = dict(zip(HOME_JOINT_NAMES, HOME_JOINT_VALUES))
    deadline = time.monotonic() + _HOME_TIMEOUT

    while time.monotonic() < deadline:
        js = node.joint_state
        if js is not None and js.name and js.position:
            current = dict(zip(js.name, js.position))
            errors = [
                abs(current.get(jn, 999.0) - target[jn])
                for jn in HOME_JOINT_NAMES
            ]
            if max(errors) <= _HOME_TOLERANCE:
                gui.log(f"  \u2713 At home (max error {max(errors)*1000:.1f} mrad)")
                return True
        time.sleep(_HOME_POLL)

    gui.log(f"  \u26a0 Home not confirmed after {_HOME_TIMEOUT:.0f}s — capturing anyway")
    return False


# ──────────────────────────────────────────────────────────────────────────────
# Status poll
# ──────────────────────────────────────────────────────────────────────────────


def make_status_poll(
    node: PipelineNode | None,
    camera: Any,
    vlm_server_stage1: str = DEFAULT_VLM_SERVER,
    vlm_server_stage2: str | None = None,
) -> Callable[[], dict[str, bool]]:
    """Return a callable that reports current subsystem health for the GUI dots.

    The returned ``vlm`` flag is True only when both Stage-1 and Stage-2
    servers are healthy. If the two stages share the same URL, only one
    health check is performed.

    :param node: Active PipelineNode, or None if not connected.
    :param camera: Active camera object, or None if unavailable.
    :param vlm_server_stage1: Base URL of the Stage-1 VLM HTTP server
        (scene detection).
    :param vlm_server_stage2: Base URL of the Stage-2 VLM HTTP server
        (single-cylinder inspection). If None, defaults to the Stage-1 URL.
    :returns: Callable with signature () -> {"ros": bool, "vlm": bool, "cam": bool}.
    :rtype: Callable[[], dict[str, bool]]
    """
    if vlm_server_stage2 is None:
        vlm_server_stage2 = vlm_server_stage1

    def poll() -> dict[str, bool]:
        try:
            ros_ok = node is not None and node.is_connected()
        except Exception:
            ros_ok = False

        def _check(url: str) -> bool:
            try:
                r = requests.get(f"{url}/health", timeout=1)
                return r.json().get("status") == "ok"
            except Exception:
                return False

        vlm_ok = _check(vlm_server_stage1)
        if vlm_ok and vlm_server_stage2 != vlm_server_stage1:
            vlm_ok = _check(vlm_server_stage2)
        return {"ros": ros_ok, "vlm": vlm_ok, "cam": camera is not None}

    return poll


# ──────────────────────────────────────────────────────────────────────────────
# Executor factory
# ──────────────────────────────────────────────────────────────────────────────


def make_executor(
    node: PipelineNode | None,
    camera: Any,
    detector: ArucoDetector | None,
    T_ee_cam: np.ndarray,
    vlm_server_stage1: str = DEFAULT_VLM_SERVER,
    vlm_server_stage2: str | None = None,
) -> Callable[[str, dict[int, str]], None]:
    """Return the on_execute(command, container_map) callable.

    Modes are read live from the GUI on each call:

    - normal      — full pipeline including robot movement
    - dry_run     — moves to pre-grasp only, no gripper/place
    - vision_only — capture + VLM + validate only, no robot movement

    Inject the GUI reference after PipelineGUI is built::

        on_execute.state["gui"] = gui

    :param node: Active PipelineNode.
    :param camera: Active camera object.
    :param detector: Active ArucoDetector.
    :param T_ee_cam: 4×4 hand-eye calibration transform (camera → end-effector).
    :param vlm_server_stage1: Base URL of the Stage-1 VLM server (scene
        detection). Used for the per-scene bounding-box pass.
    :param vlm_server_stage2: Base URL of the Stage-2 VLM server
        (single-cylinder inspection). Only used when the GUI toggle is ON.
        If None, defaults to the Stage-1 URL.
    :returns: Bound on_execute callable with a .state dict attribute.
    :rtype: Callable[[str, dict[int, str]], None]
    """
    if vlm_server_stage2 is None:
        vlm_server_stage2 = vlm_server_stage1
    state: dict[str, Any] = {"gui": None, "camera": camera, "detector": detector}

    def on_execute(command: str, container_map: dict[int, str]) -> None:
        gui = state["gui"]
        if gui is None:
            logger.error("on_execute called before gui was injected")
            return
        modes = gui.get_modes()
        _dry_run = modes.get("dry_run", False)
        _vision_only = modes.get("vision_only", False)
        _skip_validation = modes.get("skip_validation", False)
        _two_stage = modes.get("two_stage_inspection", False)
        _run(
            command, container_map, gui, node,
            state["camera"], state["detector"],
            T_ee_cam, vlm_server_stage1, vlm_server_stage2,
            _dry_run, _vision_only, _skip_validation,
            _two_stage,
        )

    on_execute.state = state  # type: ignore[attr-defined]
    return on_execute


# ──────────────────────────────────────────────────────────────────────────────
# Pipeline
# ──────────────────────────────────────────────────────────────────────────────


def _run(
    command: str,
    container_map: dict[int, str],
    gui: Any,
    node: PipelineNode | None,
    camera: Any,
    detector: ArucoDetector | None,
    T_ee_cam: np.ndarray,
    vlm_server_stage1: str,
    vlm_server_stage2: str,
    dry_run: bool = False,
    vision_only: bool = False,
    skip_validation: bool = False,
    two_stage_inspection: bool = False,
) -> None:
    """Full pipeline. Runs in a background thread (started by the GUI)."""
    # ── Load ground truth snapshot for this run ───────────────────────────
    gt_snapshot = None
    gt_path = pathlib.Path(__file__).parent / "ground_truth.json"
    try:
        gt_data = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_snapshot = gt_data.get("objects", [])
    except Exception:
        pass  # no ground truth file — collector will use its own

    # ── Run log — built incrementally, saved in finally block ─────────────
    run_log: dict[str, Any] = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "command": command,
        "container_map": {str(k): v for k, v in container_map.items()},
        "dry_run": dry_run,
        "vision_only": vision_only,
        "skip_validation": skip_validation,
        "two_stage_inspection": two_stage_inspection,
        "completed": False,
        "error": None,
        "timing": {},
        "ground_truth": gt_snapshot,
    }
    t_start = time.monotonic()

    try:
        # 0. Move to home position (skip if already there)
        if node is not None:
            if _is_at_home(node):
                gui.set_state("Already at home", _YEL)
                gui.log("Already at home \u2014 skipping move")
                if not vision_only:
                    node.gripper_open()  # ensure gripper is open for pick
            else:
                gui.set_state("Moving to home...", _YEL)
                gui.log("Moving to home position...")
                node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
                if not vision_only:
                    node.gripper_open()  # open gripper at home — ready for pick

                # Wait until joints have physically reached home.
                # move_to_joint_goal returns when the trajectory is accepted,
                # not when the robot finishes moving — so we verify here.
                _wait_for_home(node, gui)

        if vision_only:
            gui.chat_sys(
                "\U0001f441 VISION ONLY — will capture, run VLM and validate. "
                "No execution."
            )

        if skip_validation:
            gui.chat_sys(
                "\u26a0 NO VALIDATION — all VLM outputs will be sent directly "
                "to execution without validation checks."
            )

        # 1. Capture
        gui.set_state("Capturing image...", _YEL)

        use_dataset, session_name = gui.get_dataset_selection()
        active_camera = camera

        if use_dataset and session_name:
            if gui._dataset_camera is None:
                gui.chat_sys("\u26a0 Dataset not loaded — select a session first.")
                return
            active_camera = gui._dataset_camera
            gui.log(
                f"Using dataset: {session_name} "
                f"frame {active_camera.current_index + 1}/"
                f"{active_camera.num_frames}"
            )
        elif use_dataset and not session_name:
            gui.chat_sys("\u26a0 Dataset mode active but no session selected.")
            return

        gui.log(
            "Capturing image from D435..."
            if not use_dataset
            else "Loading frame from dataset..."
        )

        if active_camera is None:
            gui.chat_sys("\u26a0 No camera connected — aborting.")
            return

        # Flush stale buffered frames, then capture with median-averaged depth.
        # The D435 streams at 30fps continuously — after the robot moved to home,
        # the buffer contains old frames from during the motion.
        # flush_frames(15) discards ~500ms of stale data.
        # capture(depth_frames=5) then takes 5 fresh frames and returns the
        # per-pixel median depth — much more robust than a single frame.
        if hasattr(active_camera, "flush_frames"):
            active_camera.flush_frames(count=15)

        time.sleep(2.0)
        color, depth = active_camera.capture()
        gui.log(f"Image captured: {color.shape[1]}\u00d7{color.shape[0]} (depth: 5-frame median)")
        gui.update_image(color)

        # 2. Compute T_base_cam
        T_base_cam = np.eye(4)
        if use_dataset and session_name:
            pose_path = (
                pathlib.Path("data") / session_name / "poses"
                / f"{active_camera.current_index:05d}.npy"
            )
            if pose_path.exists():
                T_base_ee = np.load(str(pose_path))
                if T_ee_cam is not None:
                    T_base_cam = T_base_ee @ T_ee_cam
                gui.log(f"Loaded pose from dataset: {pose_path.name}")
            else:
                gui.log("\u26a0 No pose file for this frame — using identity")
        elif node is not None and T_ee_cam is not None:
            T_base_ee = node.get_tcp_pose_matrix()
            if T_base_ee is not None:
                T_base_cam = T_base_ee @ T_ee_cam
            else:
                gui.log("\u26a0 Could not read TCP pose — using identity")

        # 3. Detect containers
        gui.set_state("Detecting containers...", _YEL)
        gui.log("Running ArUco container detection...")
        annotated = color.copy()
        container_positions: dict[int, np.ndarray] = {}

        active_detector = detector
        if active_detector is None and active_camera is not None:
            active_detector = ArucoDetector(active_camera.K, active_camera.dist)
            gui.log("Built ArUco detector from dataset intrinsics")

        result = None
        if active_detector is not None:
            result = active_detector.detect_containers(color)
            if result.detected_ids:
                for mid in result.detected_ids:
                    T_base_marker = T_base_cam @ result.poses[mid]
                    container_positions[mid] = T_base_marker
                annotated = result.annotated_image
                gui.log(f"Containers detected: IDs {result.detected_ids}")
                for mid, T in container_positions.items():
                    p = T[:3, 3]
                    gui.log(f"  Container {mid}: x={p[0]:.3f} y={p[1]:.3f} z={p[2]:.3f}")
                gui.update_image(annotated)
            else:
                gui.log("\u26a0 No containers detected — continuing")

        # 4. Mask container regions before VLM
        vlm_input = color
        if result is not None and result.detected_ids:
            container_size = gui.get_container_size()
            vlm_input = _mask_containers(color, active_camera.K, result.poses, container_size)
            gui.log(f"Masked {len(result.detected_ids)} container region(s) in image ({container_size})")

        # 4b. Apply pre-VLM filters
        filters = gui.get_filter_modes()
        _filter = ImageFilter(
            bg_depth=filters["bg_depth"],
            bg_color=filters["bg_color"],
        )
        vlm_input = _filter.apply(
            vlm_input,
            depth_image=depth,
            K=active_camera.K,
            T_base_cam=T_base_cam,
        )
        gui.update_image(vlm_input)
        gui.log(
            f"Filters applied — depth_bg={filters['bg_depth']} "
            f"color_bg={filters['bg_color']}"
        )

        # 5. Call VLM
        gui.set_state("Querying VLM...", _YEL)
        gui.log(f"Sending to VLM (Stage 1): '{command}'")
        t_vlm_start = time.monotonic()

        if not check_server(vlm_server_stage1):
            is_gemini = "5001" in vlm_server_stage1
            server_name = "vlm_server_gemini.py" if is_gemini else "vlm_server.py"
            gui.chat_vlm(
                f"\u26a0 Stage-1 VLM server not available at {vlm_server_stage1}\n"
                f"  Start it with: python3 {server_name}"
            )
            gui.update_image(annotated)
            return

        gui_n_runs, gui_min_votes = gui.get_vlm_consensus()
        if two_stage_inspection:
            # Consensus applies to Stage 2 (inspection), not Stage 1 (detection).
            # Detection runs once — bbox localisation doesn't benefit from voting
            # and the extra calls would triple-or-quintuple scene-parse latency
            # without improving results.
            n_runs = 1
            min_votes = 1
            stage2_consensus_n = gui_n_runs
            stage2_consensus_min = gui_min_votes
            if stage2_consensus_n > 1:
                gui.log(
                    f"Two-stage ON: Stage 1 runs 1\u00d7, "
                    f"Stage 2 runs {stage2_consensus_n}\u00d7 "
                    f"(min consensus: {stage2_consensus_min}/{stage2_consensus_n})"
                )
        else:
            # Single-stage: original behaviour — Stage 1 honours the GUI consensus.
            n_runs = gui_n_runs
            min_votes = gui_min_votes
            stage2_consensus_n = 1
            stage2_consensus_min = 1
            if n_runs > 1:
                gui.log(f"Running VLM {n_runs}\u00d7 (min consensus: {min_votes}/{n_runs})")

        vlm_result = vlm_parse(
            bgr_image=vlm_input,
            depth_image=depth,
            command=command,
            K=active_camera.K,
            T_base_cam=T_base_cam,
            server_url=vlm_server_stage1,
        )
        tasks: list[dict[str, Any]] = vlm_result.get("tasks", [])
        run_log["timing"]["vlm_s"] = round(time.monotonic() - t_vlm_start, 2)
        run_log["vlm_raw_tasks"] = [
            {k: v for k, v in t.items() if k not in ("pick_position_cam",)}
            for t in tasks
        ]
        run_log["vlm_task_count"] = len(tasks)
        run_log["n_consensus_runs"] = n_runs
        run_log["stage2_consensus_n"] = stage2_consensus_n
        run_log["stage2_consensus_min"] = stage2_consensus_min

        if not tasks:
            gui.update_image(annotated)
            gui.chat_vlm(f"\u2717 VLM failed: {vlm_result.get('error', 'unknown')}")
            return

        if n_runs <= 1:
            lines = [f"VLM detected: {len(tasks)} task(s)"]
            for t in tasks:
                lines.append(
                    f"  \u2022 {t.get('object', '?')} \u2192 {t.get('target', '?')}"
                    f" (conf: {t.get('confidence', 0):.2f})"
                )
            gui.chat_vlm("\n".join(lines))

        # 6. Validate — two stages
        gui.set_state("Validating tasks...", _YEL)
        gui.log(f"Validating {len(tasks)} task(s)...")

        def _run_vlm_once() -> list[dict[str, Any]]:
            r = vlm_parse(
                bgr_image=vlm_input,
                depth_image=depth,
                command=command,
                K=active_camera.K,
                T_base_cam=T_base_cam,
                server_url=vlm_server_stage1,
            )
            return r.get("tasks", [])

        def _run_callback(run_idx: int, run_tasks: list[dict[str, Any]]) -> None:
            if n_runs > 1:
                lines = [f"Run {run_idx}/{n_runs}: {len(run_tasks)} task(s)"]
                for t in run_tasks:
                    lines.append(
                        f"  \u2022 {t.get('object', '?')} \u2192 {t.get('target', '?')}"
                        f" (conf: {t.get('confidence', 0):.2f})"
                    )
            else:
                lines = [f"Detected {len(run_tasks)} task(s):"]
                for t in run_tasks:
                    lines.append(
                        f"  {t.get('object', '?')} \u2192 {t.get('target', '?')}"
                        f" (conf: {t.get('confidence', 0):.2f})"
                    )
            gui.chat_vlm("\n".join(lines))

        # Stage 1: semantic gate (VLM output quality + consensus)
        semantic_ok, semantic_rejected = validate_semantic(
            tasks=tasks,
            image_shape=color.shape,
            n_runs=n_runs,
            min_votes=min_votes,
            run_fn=_run_vlm_once,
            run_callback=_run_callback if n_runs > 1 else None,
        )
        gui.log(f"  Semantic: {len(semantic_ok)} ok, {len(semantic_rejected)} rejected")

        # Draw bboxes from consensus result — only confirmed tasks shown
        viz = annotated.copy()
        for t in semantic_ok:
            bbox = t.get("bbox")
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                label = t.get("object", "?")
                conf = t.get("confidence", 0)
                votes_str = f" [{t.get('votes', 1)}/{n_runs}]" if n_runs > 1 else ""
                cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(
                    viz, f"{label} {conf:.2f}{votes_str}",
                    (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1,
                )
                (px, py), _, _ = find_top_face(
                    [x1, y1, x2, y2], depth, active_camera.K, T_base_cam,
                )
                if px is not None:
                    cv2.circle(viz, (px, py), 5, (0, 255, 0), -1)
                    cv2.circle(viz, (px, py), 7, (0, 0, 0), 1)
                    cv2.putText(viz, "pick", (px + 8, py + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        gui.update_image(viz)

        # Consensus summary (only when multiple runs)
        if n_runs > 1:
            lines = [f"Consensus summary ({n_runs} runs, min {min_votes} votes):"]
            for t in semantic_ok:
                votes = t.get("votes", 1)
                lines.append(
                    f"  \u2713 {t.get('object', '?')} \u2192 {t.get('target', '?')}"
                    f" [{votes}/{n_runs} runs]"
                )
            for t, reason in semantic_rejected:
                if "consensus" in reason:
                    votes = t.get("votes", 0)
                    lines.append(
                        f"  \u2717 {t.get('object', '?')} rejected"
                        f" [{votes}/{n_runs} runs]"
                    )
            gui.chat_vlm("\n".join(lines))

        # ── Stage-2: two-stage inspection (Task 2) ────────────────────────────
        # Runs only when the GUI toggle is ON. For each semantically-valid
        # task (up to MAX_INSPECTION_CYLINDERS), crop its bbox from the raw
        # colour image with padding, upscale, and send to /inspect. Overwrite
        # the task's condition/defect_type/target fields with the result.
        # Inspection failures (bad JSON, timeout, server error) remove the
        # task from ``semantic_ok`` and add it to ``inspection_rejected`` so
        # the validator's reject list surfaces them.
        inspection_rejected: list[tuple[dict, str]] = []
        inspection_log: list[dict] = []
        if two_stage_inspection and semantic_ok:
            t_insp_start = time.monotonic()
            gui.set_state("Stage-2 inspection...", _YEL)
            n_inspect = min(len(semantic_ok), MAX_INSPECTION_CYLINDERS)
            if len(semantic_ok) > MAX_INSPECTION_CYLINDERS:
                gui.log(
                    f"\u26a0 Stage-2: capping inspection at "
                    f"{MAX_INSPECTION_CYLINDERS} of {len(semantic_ok)} tasks"
                )
            gui.log(f"Stage-2 inspection: processing {n_inspect} task(s)")

            inspected_ok: list[dict] = []
            # Use the raw colour image (not vlm_input) — we want maximum
            # detail when cropping and masking would hide context near
            # container edges.
            source_image = color

            for i, task in enumerate(semantic_ok[:n_inspect]):
                obj_name = task.get("object", "?")
                bbox = task.get("bbox", [])
                if not (isinstance(bbox, list) and len(bbox) == 4):
                    reason = "[inspection/bad_bbox] cannot crop without valid bbox"
                    gui.log(f"  \u2717 {obj_name}: {reason}")
                    inspection_rejected.append((task, reason))
                    inspection_log.append({
                        "object": obj_name, "success": False, "reason": reason,
                    })
                    continue

                try:
                    crop = _crop_and_upscale(source_image, bbox)
                except Exception as e:
                    reason = f"[inspection/crop_failed] {e}"
                    gui.log(f"  \u2717 {obj_name}: {reason}")
                    inspection_rejected.append((task, reason))
                    inspection_log.append({
                        "object": obj_name, "success": False, "reason": reason,
                    })
                    continue

                if stage2_consensus_n > 1:
                    gui.log(
                        f"  \u279c Inspecting {i + 1}/{n_inspect}: {obj_name} "
                        f"(crop {crop.shape[1]}x{crop.shape[0]}, "
                        f"{stage2_consensus_n}\u00d7 consensus)"
                    )
                else:
                    gui.log(
                        f"  \u279c Inspecting {i + 1}/{n_inspect}: {obj_name} "
                        f"(crop {crop.shape[1]}x{crop.shape[0]})"
                    )
                gui.update_image(crop)
                result = _inspect_with_consensus(
                    crop,
                    server_url=vlm_server_stage2,
                    n_runs=stage2_consensus_n,
                    min_votes=stage2_consensus_min,
                    jpeg_quality=INSPECTION_JPEG_QUALITY,
                )

                if not result.get("success"):
                    reason = f"[inspection/vlm_failed] {result.get('error', 'unknown')}"
                    gui.log(f"  \u2717 {obj_name}: {reason}")
                    inspection_rejected.append((task, reason))
                    inspection_log.append({
                        "object": obj_name,
                        "success": False,
                        "reason": reason,
                        "votes": result.get("votes"),
                        "n_runs": result.get("n_runs"),
                    })
                    continue

                condition = result.get("condition")
                defect_type = result.get("defect_type")
                # Overwrite the task routing based on inspection result.
                task["condition"] = condition
                task["defect_type"] = defect_type
                task["inspection_confidence"] = result.get("confidence")
                task["inspection_checks"] = result.get("checks")
                task["inspection_description"] = result.get("top_face_description")

                if condition == "defective":
                    task["target"] = "reject container"
                    # Override the measured pick Z: defective top-faces give
                    # outlier depth readings (hole bottoms, groove floors,
                    # d_shape cuts) that would otherwise fail workspace and
                    # size validation. Also mark the task so the size check
                    # in validate_feasibility is skipped for this task.
                    pick_pos = task.get("pick_position_base")
                    if pick_pos is not None and len(pick_pos) >= 3:
                        orig_z = pick_pos[2]
                        task["pick_position_base"] = [pick_pos[0], pick_pos[1], DEFECT_PICK_Z]
                        task["pick_z_overridden"] = True
                        task["pick_z_original"] = orig_z
                        gui.log(
                            f"    \u21aa pick z: {orig_z:.3f}m \u2192 "
                            f"{DEFECT_PICK_Z:.3f}m (defect override)"
                        )
                    task["skip_size_check"] = True

                    if stage2_consensus_n > 1:
                        vote_summary = _vote_summary(result.get("votes") or [])
                        gui.log(
                            f"  \u2718 {obj_name}: defective ({defect_type}) "
                            f"\u2192 reject container [{vote_summary}]"
                        )
                    else:
                        gui.log(
                            f"  \u2718 {obj_name}: defective ({defect_type}) "
                            f"\u2192 reject container"
                        )
                else:
                    if stage2_consensus_n > 1:
                        vote_summary = _vote_summary(result.get("votes") or [])
                        gui.log(
                            f"  \u2713 {obj_name}: good \u2192 keeps target "
                            f"'{task.get('target', '?')}' [{vote_summary}]"
                        )
                    else:
                        gui.log(
                            f"  \u2713 {obj_name}: good \u2192 keeps target "
                            f"'{task.get('target', '?')}'"
                        )

                inspected_ok.append(task)
                inspection_log.append({
                    "object": obj_name,
                    "success": True,
                    "condition": condition,
                    "defect_type": defect_type,
                    "confidence": result.get("confidence"),
                    "checks": result.get("checks"),
                    "target": task.get("target"),
                    "votes": result.get("votes"),
                    "n_runs": result.get("n_runs"),
                })

            # Any tasks beyond the cap are passed through unchanged so the
            # pipeline still runs to completion — they just weren't inspected.
            if len(semantic_ok) > MAX_INSPECTION_CYLINDERS:
                inspected_ok.extend(semantic_ok[MAX_INSPECTION_CYLINDERS:])

            semantic_ok = inspected_ok
            run_log["timing"]["inspection_s"] = round(
                time.monotonic() - t_insp_start, 2
            )
            run_log["inspection"] = inspection_log
            gui.update_image(viz)

            # ── Stage-2 chat summary (same structure as Stage-1 output) ──────
            # Mirrors the Stage-1 "VLM detected: N task(s)" block so the two
            # runs appear side-by-side in the VLM chat panel. Each line shows
            # the object, its post-inspection target, and — for defective
            # parts — the specific defect label returned by the VLM. When
            # Stage-2 consensus is active, per-cylinder vote breakdowns are
            # appended so disagreement patterns are visible at a glance.
            if stage2_consensus_n > 1:
                header = (
                    f"Stage-2 inspected: {len(inspection_log)} task(s) "
                    f"({stage2_consensus_n}\u00d7 consensus, "
                    f"min {stage2_consensus_min})"
                )
            else:
                header = f"Stage-2 inspected: {len(inspection_log)} task(s)"
            inspect_lines = [header]
            for entry in inspection_log:
                obj = entry.get("object", "?")
                votes = entry.get("votes") or []
                vote_tag = (
                    f" [{_vote_summary(votes)}]"
                    if stage2_consensus_n > 1 and votes else ""
                )
                if not entry.get("success"):
                    reason = entry.get("reason", "unknown")
                    inspect_lines.append(
                        f"  \u2717 {obj} \u2192 inspection failed: {reason}{vote_tag}"
                    )
                    continue
                condition = entry.get("condition", "?")
                target = entry.get("target", "?")
                conf = entry.get("confidence", 0.0) or 0.0
                if condition == "defective":
                    defect = entry.get("defect_type") or "unknown"
                    inspect_lines.append(
                        f"  \u2022 {obj} \u2192 {target}"
                        f" (defect: {defect}, conf: {conf:.2f}){vote_tag}"
                    )
                else:
                    inspect_lines.append(
                        f"  \u2022 {obj} \u2192 {target}"
                        f" (good, conf: {conf:.2f}){vote_tag}"
                    )
            gui.chat_vlm("\n".join(inspect_lines))

        # ── Stage-1-only defective override ───────────────────────────────────
        # When two-stage inspection is OFF, Stage 1's prompt can itself label
        # a task as defective via its defect_check_enabled path. Those tasks
        # never passed through the Stage-2 loop above, so apply the same
        # pick-z override and skip-size-check flag here. Safe no-op if the
        # flags are already set by the Stage-2 branch.
        if not two_stage_inspection:
            for task in semantic_ok:
                if task.get("condition") != "defective":
                    continue
                if task.get("pick_z_overridden"):
                    continue  # already handled (shouldn't happen in this branch)
                task["target"] = "reject container"
                pick_pos = task.get("pick_position_base")
                if pick_pos is not None and len(pick_pos) >= 3:
                    orig_z = pick_pos[2]
                    task["pick_position_base"] = [pick_pos[0], pick_pos[1], DEFECT_PICK_Z]
                    task["pick_z_overridden"] = True
                    task["pick_z_original"] = orig_z
                    obj_name = task.get("object", "?")
                    gui.log(
                        f"  Stage-1 defect override {obj_name}: pick z "
                        f"{orig_z:.3f}m \u2192 {DEFECT_PICK_Z:.3f}m"
                    )
                task["skip_size_check"] = True

        # Stage 2: feasibility gate (physical executability)
        valid_tasks, feasibility_rejected = validate_feasibility(
            tasks=semantic_ok,
            pipeline_node=node,
            container_positions=container_positions,
            skip_ik=(node is None),
            K=active_camera.K,
        )
        gui.log(
            f"  Feasibility: {len(valid_tasks)} ok, "
            f"{len(feasibility_rejected)} rejected"
        )

        all_rejected = semantic_rejected + inspection_rejected + feasibility_rejected
        gui.show_tasks(valid_tasks, all_rejected)
        gui.log(
            f"Validation: {len(valid_tasks)} accepted, "
            f"{len(all_rejected)} rejected total"
        )

        # ── Log validation results ────────────────────────────────────────────
        run_log["timing"]["validation_s"] = round(time.monotonic() - t_vlm_start - run_log["timing"]["vlm_s"], 2)
        run_log["semantic_ok"] = len(semantic_ok)
        run_log["semantic_rejected"] = [
            {"object": t.get("object"), "reason": r} for t, r in semantic_rejected
        ]
        run_log["inspection_rejected"] = [
            {"object": t.get("object"), "reason": r} for t, r in inspection_rejected
        ]
        run_log["feasibility_ok"] = len(valid_tasks)
        run_log["feasibility_rejected"] = [
            {"object": t.get("object"), "reason": r} for t, r in feasibility_rejected
        ]
        run_log["valid_tasks"] = [
            {
                "object": t.get("object"),
                "target": t.get("target"),
                "confidence": t.get("confidence"),
                "bbox": t.get("bbox"),
                "pick_position_base": t.get("pick_position_base"),
                "votes": t.get("votes"),
                "condition": t.get("condition"),
                "defect_type": t.get("defect_type"),
                "inspection_confidence": t.get("inspection_confidence"),
            }
            for t in valid_tasks
        ]

        if not valid_tasks:
            if not skip_validation:
                gui.chat_sys("\u2717 No valid tasks after validation.")
                return
            else:
                gui.log("  \u26a0 No tasks passed validation — but skip_validation is ON")

        if vision_only:
            gui.chat_sys(
                "\U0001f441 VISION ONLY complete — pipeline stopped before execution."
            )
            return

        # When skip_validation: execute ALL raw VLM tasks, not just validated ones
        if skip_validation:
            execute_tasks = tasks  # raw VLM output — no filtering
            gui.chat_sys(
                f"\u26a0 NO VALIDATION: executing all {len(execute_tasks)} VLM tasks "
                f"(validation would have kept {len(valid_tasks)}, "
                f"rejected {len(all_rejected)})"
            )
        else:
            execute_tasks = valid_tasks

        # 7. Execute
        if node is None:
            gui.chat_sys("\u26a0 No robot connected — skipping execution.")
            return

        if dry_run:
            gui.chat_sys(
                "\U0001f536 DRY RUN — moving to pre-grasp positions only. "
                "No gripper, no place, no home."
            )

        success_count = 0
        execution_rejected: list[tuple[dict, str]] = []
        execution_log: list[dict] = []
        container_size = gui.get_container_size()
        gui.log(f"Container size: {container_size}")
        t_exec_start = time.monotonic()
        for i, task in enumerate(execute_tasks):
            obj_name = task.get("object", "?")
            gui.set_state(f"Executing {i + 1}/{len(execute_tasks)}: {obj_name}", _YEL)
            gui.log(f"Task {i + 1}: {obj_name} \u2192 {task.get('target', '?')}")
            t_task = time.monotonic()
            ok, reason = _pick_and_place(
                task, container_positions, container_map, node, gui,
                dry_run=dry_run, container_size=container_size,
            )
            if ok:
                success_count += 1
            else:
                execution_rejected.append((task, reason))
            execution_log.append({
                "object": obj_name,
                "target": task.get("target", "?"),
                "success": ok,
                "failure_reason": reason if not ok else None,
                "time_s": round(time.monotonic() - t_task, 2),
            })
            gui.log(
                f"  {chr(10003) if ok else chr(10007)} "
                f"Task {i + 1} {'done' if ok else 'failed'}"
            )
        node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)

        # Refresh task panel: flip any execution-failed tasks from green to red
        if execution_rejected:
            failed_ids = {id(t) for t, _ in execution_rejected}
            gui.show_tasks(
                [t for t in execute_tasks if id(t) not in failed_ids],
                all_rejected + execution_rejected,
            )

        summary = f"Completed {success_count}/{len(execute_tasks)} tasks successfully."
        gui.chat_sys(summary)
        gui.log(summary)

        # ── Log execution results ─────────────────────────────────────────────
        run_log["timing"]["execution_s"] = round(time.monotonic() - t_exec_start, 2)
        run_log["execution"] = execution_log
        run_log["execution_success"] = success_count
        run_log["execution_total"] = len(execute_tasks)
        run_log["completed"] = True

    except Exception as e:
        gui.log(f"\u2717 Pipeline error: {e}")
        gui.chat_sys(f"\u2717 Pipeline error: {e}")
        logger.exception("Pipeline exception")
        run_log["error"] = str(e)

    finally:
        run_log["timing"]["total_s"] = round(time.monotonic() - t_start, 2)
        log_path = _save_run_log(run_log)
        if log_path:
            gui.log(f"Run log saved: {log_path}")
        gui.set_busy(False)


# ──────────────────────────────────────────────────────────────────────────────
# Pick-and-place
# ──────────────────────────────────────────────────────────────────────────────


def _pick_and_place(
    task: dict[str, Any],
    container_positions: dict[int, np.ndarray],
    container_map: dict[int, str],
    node: PipelineNode,
    gui: Any,
    dry_run: bool = False,
    container_size: str = "small",
) -> tuple[bool, str]:
    """Execute a single pick-and-place task on the robot.

    Has two execution paths:

    - Container branch (Task 1 / Task 2 good parts): blended pick → place
      sequence with ArUco-tracked container resolution and 4-slot tracking.
    - Reject branch (Task 2 defective parts): triggered when ``target``
      contains ``"reject"``. Skips container/slot logic entirely and drops
      the part at ``REJECT_POSITION_BASE`` via three separate moves with
      stops: pick → HOME_TCP_POSE → REJECT_POSITION_BASE → HOME_TCP_POSE.

    Uses constant orientation (GRASP_QUATERNION) throughout both branches.
    No mid-task reorientation or planner switching — maximises reliability
    under WSL2 timing jitter.

    :param task: Validated task dict from the VLM/validator.
    :param container_positions: Mapping of marker_id → 4×4 base-frame pose.
    :param container_map: Mapping of marker_id → colour label string.
    :param node: Active PipelineNode.
    :param gui: Active PipelineGUI instance.
    :param dry_run: If True, only move to pre-grasp then return home.
    :param container_size: ``"small"`` or ``"large"`` — selects the matching
        place offsets and slot pitch. Ignored on the reject branch.
    :returns: ``(True, "ok")`` on success, or ``(False, reason_str)`` on failure.
    :rtype: tuple[bool, str]
    """
    pos = task.get("pick_position_base")
    if pos is None:
        gui.log("  \u2717 No pick position")
        return False, "execution/no_pick_position"

    gui.log(f"  Pick pos (base): x={pos[0]:.3f} y={pos[1]:.3f} z={pos[2]:.3f} m")

    # Detect reject target early — skips container map / slot logic entirely.
    # Triggered by Task 2 (quality control) when a defective cylinder is found.
    target_desc = task.get("target", "").lower()
    is_reject = "reject" in target_desc

    # Variables only used on the non-reject (container) path.
    target_id: int | None = None
    slot_idx: int | None = None
    place_pos: np.ndarray | None = None

    if is_reject:
        gui.log(
            f"  \u29d6 Reject target — will drop at "
            f"{tuple(round(v, 3) for v in REJECT_POSITION_BASE)}"
        )
    else:
        # Resolve target container from color map
        for mid, color_str in container_map.items():
            if color_str.lower() not in ("unassigned", "") and color_str.lower() in target_desc:
                target_id = mid
                break

        if target_id is None:
            gui.log(f"  \u2717 Cannot match '{target_desc}' to a container")
            return False, f"execution/no_container_match for '{target_desc}'"

        place_T = container_positions.get(target_id)
        if place_T is None:
            gui.log(f"  \u2717 Container ID {target_id} not in scene")
            return False, f"execution/container_{target_id}_not_detected"

        place_T = np.array(place_T)

        # Find first empty slot for this container
        slot_states = gui.get_slot_states()
        container_slots = slot_states.get(target_id, [False, False, False, False])
        slot_idx = next((i for i, occupied in enumerate(container_slots) if not occupied), None)

        if slot_idx is None:
            gui.log(f"  \u2717 Container {target_id} is full — all 4 slots occupied")
            return False, f"execution/container_{target_id}_full"

        gui.log(f"  Using slot {slot_idx + 1} of container {target_id}")

        # Select place geometry constants based on container size
        if container_size == "large":
            place_offset_x = PLACE_OFFSET_MARKER_X_LARGE
            place_offset_y = PLACE_OFFSET_MARKER_Y_LARGE
            slot_offsets = SLOT_OFFSETS_LARGE
        else:
            place_offset_x = PLACE_OFFSET_MARKER_X
            place_offset_y = PLACE_OFFSET_MARKER_Y
            slot_offsets = SLOT_OFFSETS

        # Compute place position: base offset + slot offset in marker local frame
        marker_origin = place_T[:3, 3]
        marker_x = place_T[:3, 0]  # red arrow
        marker_y = place_T[:3, 1]  # green arrow
        dx = place_offset_x + slot_offsets[slot_idx][0]
        dy = place_offset_y + slot_offsets[slot_idx][1]
        place_pos = marker_origin + dx * marker_x + dy * marker_y

    try:
        ori = GRASP_QUATERNION

        # Pick: convert fingertip target (cylinder top - descent) to flange position
        fingertip_pick = [pos[0] - 0.005, pos[1] - 0.007, pos[2] - PICK_Z_DESCENT]
        pick_xyz = _fingertip_to_flange(fingertip_pick, ori)
        pre_pick = (pick_xyz[0], pick_xyz[1], pick_xyz[2] + PRE_GRASP_OFFSET_Z)

        if dry_run:
            if not node.move_to_pose_goal(pre_pick, ori, pos_tolerance=PRE_GRASP_ZONE):
                gui.log("  \u2717 Pre-grasp failed")
                return False, "execution/dry_run_pre_grasp_failed"
            gui.log(f"  \U0001f536 DRY RUN: pre-grasp {[round(x, 3) for x in pre_pick]} — stopping")
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return True, "ok"

        # ── Reject branch ────────────────────────────────────────────────────
        # Sequence: pick (blended) → close gripper → HOME_TCP_POSE (stop)
        #           → REJECT_POSITION_BASE (stop) → open gripper
        #           → HOME_TCP_POSE (stop)
        # Three separate moves with stops between them — not blended.
        if is_reject:
            # 1. Approach: pre_pick → pick_xyz (two separate moves, no blending)
            gui.log("  \u2192 Approaching pick...")
            if not node.move_to_pose_goal(pre_pick, ori):
                gui.log("  \u2717 Pick approach failed — opening gripper, returning home")
                node.gripper_open()
                node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
                return False, "execution/pick_approach_failed"
            if not node.move_to_pose_goal(pick_xyz, ori):
                gui.log("  \u2717 Pick approach failed — opening gripper, returning home")
                node.gripper_open()
                node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
                return False, "execution/pick_approach_failed"

            # 2. Close gripper
            node.gripper_close()

            # 3. Move to HOME_TCP_POSE (stop)
            gui.log("  \u2192 Moving to home TCP pose...")
            if not node.move_to_pose_goal(HOME_TCP_POSE[:3], HOME_TCP_POSE[3:]):
                gui.log("  \u2717 Move to home TCP pose failed — opening gripper, returning home")
                node.gripper_open()
                node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
                return False, "execution/reject_home_move_failed"

            # 4. Move to REJECT_POSITION_BASE (stop)
            gui.log("  \u2192 Moving above reject box...")
            if not node.move_to_joint_goal(HOME_JOINT_NAMES, REJECT_JOINT_VALUES):
                gui.log("  \u2717 Move to reject position failed — opening gripper, returning home")
                node.gripper_open()
                node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
                return False, "execution/reject_drop_move_failed"

            # 5. Open gripper to drop
            gui.log("  \u2192 Opening gripper to drop...")
            time.sleep(2.0)
            node.gripper_open()

            # 6. Return to HOME_TCP_POSE (stop)
            gui.log("  \u2192 Returning to home TCP pose...")
            node.move_to_pose_goal(HOME_TCP_POSE[:3], HOME_TCP_POSE[3:])
            return True, "ok"

        # ── Container branch (Task 1 / Task 2 good parts) ────────────────────
        # Place position
        place_xyz = (place_pos[0] - 0.01, place_pos[1] - 0.007, 0.34)
        pre_place = (place_xyz[0], place_xyz[1], place_xyz[2] + PRE_GRASP_OFFSET_Z)

        # 1. Approach: pre_pick → pick_xyz (two separate moves, no blending)
        gui.log("  \u2192 Approaching pick...")
        if not node.move_to_pose_goal(pre_pick, ori):
            gui.log("  \u2717 Pick approach failed — opening gripper, returning home")
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return False, "execution/pick_approach_failed"
        if not node.move_to_pose_goal(pick_xyz, ori):
            gui.log("  \u2717 Pick approach failed — opening gripper, returning home")
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return False, "execution/pick_approach_failed"

        # 2. Close gripper (waits for feedback pin or fallback sleep)
        node.gripper_close()

        # 3. Lift + place: pre_pick → pre_place → place_xyz (three separate moves)
        gui.log("  \u2192 Moving to place...")
        if not node.move_to_pose_goal(pre_pick, ori):
            gui.log("  \u2717 Place failed — opening gripper, returning home")
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return False, "execution/place_move_failed"
        if not node.move_to_pose_goal(pre_place, ori):
            gui.log("  \u2717 Place failed — opening gripper, returning home")
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return False, "execution/place_move_failed"
        if not node.move_to_pose_goal(place_xyz, ori):
            gui.log("  \u2717 Place failed — opening gripper, returning home")
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
            return False, "execution/place_move_failed"

        # 4. Open gripper at place position (waits for feedback pin or fallback sleep)
        node.gripper_open()

        # Mark slot as occupied in GUI
        gui.set_slot(target_id, slot_idx, occupied=True)

        # 5. Retract to pre_place then home TCP pose — two separate moves
        gui.log("  \u2192 Returning home...")
        node.move_to_pose_goal(pre_place, HOME_TCP_POSE[3:])
        node.move_to_pose_goal(HOME_TCP_POSE[:3], HOME_TCP_POSE[3:])
        return True, "ok"

    except Exception as e:
        gui.log(f"  \u2717 Exception: {e} — opening gripper, returning home")
        try:
            node.gripper_open()
            node.move_to_joint_goal(HOME_JOINT_NAMES, HOME_JOINT_VALUES)
        except Exception as recovery_e:
            gui.log(f"  \u26a0 Recovery move also failed: {recovery_e}")
        return False, f"execution/exception: {e}"