"""
File: validator.py
Author: Raphael Schmidt
Date: 2026-03-15
────────────────────────────────────────────────────────────────────────────────
Two-stage validation of VLM task output before any robot motion.

Stage 1 — Semantic gate (validates raw VLM output):

1. Schema      — required VLM fields present
2. Action      — only pick_and_place is allowed
3. Confidence  — must be >= CONFIDENCE_THRESHOLD
4. Bbox bounds — coordinates within image dimensions
5. Target      — non-empty string

Stage 2 — Feasibility gate (validates physical executability):

1. Depth      — pick_position_base must exist and depth_valid=True
2. Workspace  — pick position within robot reachable workspace (XY + Z)
3. Container  — pick position must not be inside a known container
4. IK         — MoveIt can find a joint solution for the pick pose

Usage::

    from validator import validate_semantic, validate_feasibility

    # Stage 1: check VLM output quality
    semantic_ok, semantic_rejected = validate_semantic(tasks, image_shape)

    # Stage 2: check physical feasibility
    valid_tasks, feasibility_rejected = validate_feasibility(
        tasks=semantic_ok,
        pipeline_node=node,
        container_positions=container_positions,  # {id: 4x4 T_base_marker}
        skip_ik=False,
    )
"""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
from shapely.geometry import Point, Polygon

log = logging.getLogger("validator")

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.5

ALLOWED_ACTIONS = {"pick_and_place"}

# Fields that must be present in raw VLM output (semantic gate).
SEMANTIC_FIELDS = ["action", "object", "bbox", "confidence", "target"]

# Cylinder geometry — all cylinders have the same dimensions.
CYLINDER_DIAMETER_M = 0.050  # 5 cm diameter
CYLINDER_SIZE_TOL = 0.30      # accept bbox within ±30% of expected pixel size
MAX_ASPECT_RATIO = 1.5       # max width/height or height/width ratio

# Consensus filtering.
CONSENSUS_IOU_THRESH = 0.8   # min bbox IoU to consider two detections the same

# Robot workspace — 4 corners of the reachable table area in base_link XY [m].
_TABLE_CORNERS = [
    (-1.03, -0.75),
    (-0.35, -0.72),
    (-0.39,  0.07),
    (-1.07,  0.03),
]

TABLE_POLYGON = Polygon(_TABLE_CORNERS)

Z_MIN = 0.02  # minimum object height in base_link [m]
Z_MAX = 1.0   # maximum object height in base_link [m]

# Container geometry — must match pipeline.py.
CONTAINER_OFFSET_X = 0.100  # marker center → container center along marker X [m]
CONTAINER_SIDE = 0.114      # container square side length [m]

# Grasp quaternion — tool pointing straight down (must match pipeline.py).
GRASP_QUATERNION = (
    -5.54889264e-01,
     8.31923041e-01,
    -4.88678344e-04,
     1.31105275e-03,
)

# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────


def _bbox_iou(a: list, b: list) -> float:
    """Return Intersection over Union of two bboxes ``[x1, y1, x2, y2]``.

    :param a: First bounding box as ``[x1, y1, x2, y2]``.
    :param b: Second bounding box as ``[x1, y1, x2, y2]``.
    :rtype: float
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _run_checks(
    tasks: list[dict],
    checks: list[tuple],
    stage: str = "",
) -> tuple[list[dict], list[tuple]]:
    """Run a list of ``(name, fn)`` checks against each task.

    :param tasks: List of task dicts to validate.
    :param checks: List of ``(check_name, check_fn)`` tuples where
        ``check_fn(task)`` returns ``(bool, str)``.
    :param stage: Stage label used in log messages and rejection reasons.
    :returns: Tuple of ``(valid_tasks, rejected_tasks)`` where rejected is a
        list of ``(task, reason)`` pairs.
    :rtype: tuple[list[dict], list[tuple]]
    """
    valid: list[dict] = []
    rejected: list[tuple] = []

    for task in tasks:
        obj_name = task.get("object", "")
        passed = True
        reason = ""

        for check_name, check_fn in checks:
            ok, msg = check_fn(task)
            if not ok:
                passed = False
                reason = f"[{stage}/{check_name}] {msg}"
                log.warning(f"Task '{obj_name}' REJECTED — {reason}")
                break
            else:
                log.debug(f"Task '{obj_name}' [{stage}/{check_name}]: OK")

        if passed:
            log.info(f"Task '{obj_name}' ACCEPTED by {stage} gate")
            valid.append(task)
        else:
            rejected.append((task, reason))

    return valid, rejected


# ──────────────────────────────────────────────────────────────────────────────
# Stage 1: Semantic checks
# ──────────────────────────────────────────────────────────────────────────────


def _check_schema(task: dict) -> tuple[bool, str]:
    """Return True if all required VLM fields are present in *task*.

    :param task: Raw VLM output dict.
    :rtype: tuple[bool, str]
    """
    for field in SEMANTIC_FIELDS:
        if field not in task:
            return False, f"Missing VLM field: '{field}'"
    return True, "ok"


def _check_action(task: dict) -> tuple[bool, str]:
    """Return True if the action field contains an allowed action.

    :param task: Raw VLM output dict.
    :rtype: tuple[bool, str]
    """
    action = task.get("action", "")
    if action not in ALLOWED_ACTIONS:
        return False, f"Unknown action: '{action}' — allowed: {ALLOWED_ACTIONS}"
    return True, "ok"


def _check_confidence(task: dict) -> tuple[bool, str]:
    """Return True if confidence meets or exceeds ``CONFIDENCE_THRESHOLD``.

    :param task: Raw VLM output dict.
    :rtype: tuple[bool, str]
    """
    conf = task.get("confidence", 0.0)
    if not isinstance(conf, (int, float)):
        return False, f"Confidence is not a number: {conf}"
    if conf < CONFIDENCE_THRESHOLD:
        return False, f"Confidence {conf:.2f} below threshold {CONFIDENCE_THRESHOLD}"
    return True, "ok"


def _check_bbox(task: dict, image_shape: tuple) -> tuple[bool, str]:
    """Return True if the bbox is a valid ``[x1, y1, x2, y2]`` within *image_shape*.

    :param task: Raw VLM output dict.
    :param image_shape: Image dimensions as ``(H, W, C)``.
    :rtype: tuple[bool, str]
    """
    bbox = task.get("bbox", [])
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, f"bbox must be [x1, y1, x2, y2], got: {bbox}"
    h, w = image_shape[:2]
    x1, y1, x2, y2 = bbox
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return False, f"bbox {bbox} out of image bounds ({w}x{h})"
    if x2 <= x1 or y2 <= y1:
        return False, f"bbox {bbox} has zero or negative dimensions"
    return True, "ok"


def _check_target(task: dict) -> tuple[bool, str]:
    """Return True if the target field is a non-empty string.

    :param task: Raw VLM output dict.
    :rtype: tuple[bool, str]
    """
    target = task.get("target", "")
    if not isinstance(target, str) or not target.strip():
        return False, "target field is empty or not a string"
    return True, "ok"


def _check_bbox_aspect_ratio(task: dict) -> tuple[bool, str]:
    """Return True if the bbox aspect ratio is within ``MAX_ASPECT_RATIO``.

    A cylinder top is roughly circular, so the bbox should be close to square.
    Very elongated bboxes indicate the VLM detected the side or made an error.

    :param task: Task dict containing a ``bbox`` key.
    :rtype: tuple[bool, str]
    """
    bbox = task.get("bbox", [])
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    if w <= 0 or h <= 0:
        return False, f"bbox has zero dimensions: {bbox}"
    ratio = max(w / h, h / w)
    if ratio > MAX_ASPECT_RATIO:
        return False, (
            f"bbox aspect ratio {ratio:.2f} exceeds max {MAX_ASPECT_RATIO} "
            f"(w={w}px, h={h}px)"
        )
    return True, "ok"


# ──────────────────────────────────────────────────────────────────────────────
# Stage 2: Feasibility checks
# ──────────────────────────────────────────────────────────────────────────────


def _check_depth(task: dict) -> tuple[bool, str]:
    """Return True if the task has a valid depth reading and pick position.

    :param task: Task dict with ``depth_valid`` and ``pick_position_base``.
    :rtype: tuple[bool, str]
    """
    if not task.get("depth_valid", False):
        return False, "No valid depth reading for pick position"
    pos = task.get("pick_position_base")
    if pos is None:
        return False, "pick_position_base is None"
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return False, f"pick_position_base has wrong format: {pos}"
    return True, "ok"


def _check_cylinder_size(
    task: dict,
    K: np.ndarray | None,
    depth_image: np.ndarray | None = None,
) -> tuple[bool, str]:
    """Return True if the detected cylinder size matches the expected 5 cm.

    Uses ``top_face_bbox`` stored by ``vlm_client.find_top_face`` — the tight
    bbox around the top-face pixel cluster. Computes the side length in pixels
    and compares it to the expected projection:
    ``expected_px = (CYLINDER_DIAMETER_M * fx) / depth_m``.

    :param task: Task dict containing ``top_face_bbox`` and
        ``pick_position_cam``.
    :param K: 3x3 camera intrinsics matrix, or None to skip the check.
    :param depth_image: Unused; reserved for future dense-depth lookup.
    :rtype: tuple[bool, str]
    """
    if K is None:
        return True, "ok (size check skipped — no K)"

    # Defective tasks carry this flag: their top-face outline is by
    # construction distorted (cam bump, hole rim, d_shape chord, missing
    # arc, groove), so the projected pixel area will legitimately fall
    # outside the good-cylinder tolerance. The upstream pipeline also
    # overrides the pick-z to a safe default for these tasks.
    if task.get("skip_size_check"):
        return True, "ok (size check skipped — defective part)"

    top_face_bbox = task.get("top_face_bbox")
    if top_face_bbox is None:
        return True, "ok (size check skipped — no top_face_bbox)"

    x1, y1, x2, y2 = top_face_bbox
    w = x2 - x1
    h = y2 - y1

    if w <= 0 or h <= 0:
        return True, "ok (size check skipped — degenerate top_face_bbox)"

    # Take the larger dimension — the cylinder is circular so both should
    # be similar; larger is the safer estimate.
    side_px = max(w, h)

    pos_cam = task.get("pick_position_cam")
    if pos_cam is None or pos_cam[2] <= 0:
        return True, "ok (size check skipped — no camera depth)"
    d = pos_cam[2]

    fx = K[0, 0]
    expected_px = (CYLINDER_DIAMETER_M * fx) / d
    lower = expected_px * (1 - CYLINDER_SIZE_TOL)
    upper = expected_px * (1 + CYLINDER_SIZE_TOL)

    if not (lower <= side_px <= upper):
        return False, (
            f"top face size {side_px:.0f}px outside expected "
            f"[{lower:.0f}, {upper:.0f}]px "
            f"(depth={d:.3f}m, expected={expected_px:.0f}px, "
            f"top_face_bbox={top_face_bbox})"
        )
    return True, "ok"


def _check_workspace(task: dict) -> tuple[bool, str]:
    """Return True if the pick position is inside the robot workspace.

    Checks both the Z range ``[Z_MIN, Z_MAX]`` and the XY table polygon.

    :param task: Task dict with ``pick_position_base`` as ``[x, y, z]``.
    :rtype: tuple[bool, str]
    """
    pos = task.get("pick_position_base")
    x, y, z = pos
    if not (Z_MIN <= z <= Z_MAX):
        return False, f"z={z:.3f}m outside [{Z_MIN}, {Z_MAX}]"
    if not TABLE_POLYGON.contains(Point(x, y)):
        return False, f"position ({x:.3f}, {y:.3f}) outside workspace polygon"
    return True, "ok"


def _check_not_in_container(
    task: dict,
    container_positions: dict,
) -> tuple[bool, str]:
    """Return True if the pick position does not fall inside any known container.

    :param task: Task dict with ``pick_position_base`` as ``[x, y, z]``.
    :param container_positions: Mapping of ``{marker_id: T_base_marker}``
        where each value is a 4x4 numpy array.
    :rtype: tuple[bool, str]
    """
    pos = task.get("pick_position_base")
    p_base = np.array(pos[:3])
    half = CONTAINER_SIDE / 2

    for mid, T in container_positions.items():
        T = np.array(T)
        R = T[:3, :3]
        t = T[:3, 3]
        p_local = R.T @ (p_base - t)
        lx, ly = p_local[0], p_local[1]
        in_x = (CONTAINER_OFFSET_X - half) <= lx <= (CONTAINER_OFFSET_X + half)
        in_y = -half <= ly <= half
        if in_x and in_y:
            return False, (
                f"pick position inside container "
                f"(marker {mid}, local=({lx:.3f},{ly:.3f}))"
            )
    return True, "ok"


def _check_ik(task: dict, pipeline_node) -> tuple[bool, str]:
    """Return True if MoveIt can find a joint solution for the pick pose.

    Retries once on failure to avoid false rejections caused by WSL2 timing
    overruns — the first plan_only call can fail due to action server
    communication hiccups, not actual kinematic infeasibility.

    Skipped when *pipeline_node* is None.

    :param task: Task dict with ``pick_position_base`` as ``[x, y, z]``.
    :param pipeline_node: ``PipelineNode`` instance, or None to skip.
    :rtype: tuple[bool, str]
    """
    if pipeline_node is None:
        return True, "ok (IK check skipped — no node)"
    pos = task["pick_position_base"]
    for attempt in range(2):
        try:
            success = pipeline_node.move_to_pose_goal(
                position=tuple(pos),
                quaternion=GRASP_QUATERNION,
                plan_only=True,
            )
            if success:
                return True, "ok"
        except Exception as e:
            if attempt == 1:
                return False, f"IK check exception: {e}"
    return False, f"IK failed for position {[round(v, 3) for v in pos]}"


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def validate_semantic(
    tasks: list[dict],
    image_shape: tuple,
    n_runs: int = 1,
    min_votes: int = 1,
    run_fn: Callable | None = None,
    run_callback: Callable | None = None,
) -> tuple[list[dict], list[tuple]]:
    """Stage 1: validate raw VLM output fields with an optional consensus filter.

    :param tasks: List of task dicts from the first VLM call.
    :param image_shape: Image dimensions as ``(H, W, C)``.
    :param n_runs: Total number of VLM runs for consensus (1 = no consensus).
    :param min_votes: Minimum runs a task must appear in to pass.
    :param run_fn: Callable ``() -> list[dict]`` for additional VLM runs.
    :param run_callback: Optional ``(run_idx, tasks)`` callback invoked after
        each run (used by the pipeline to log each run's output to chat).
    :returns: Tuple of ``(valid_tasks, rejected_tasks)`` where rejected is a
        list of ``(task, reason)`` pairs.
    :rtype: tuple[list[dict], list[tuple]]
    """
    checks = [
        ("schema",     lambda t: _check_schema(t)),
        ("action",     lambda t: _check_action(t)),
        ("confidence", lambda t: _check_confidence(t)),
        ("bbox",       lambda t: _check_bbox(t, image_shape)),
        ("target",     lambda t: _check_target(t)),
    ]

    schema_ok, schema_rejected = _run_checks(tasks, checks, stage="semantic")

    if run_callback:
        run_callback(1, schema_ok)

    if n_runs <= 1 or run_fn is None or not schema_ok:
        return schema_ok, schema_rejected

    # ── Consensus filter ──────────────────────────────────────────────────────
    all_runs = [schema_ok]
    consensus_rejected: list[tuple] = []

    for i in range(n_runs - 1):
        extra = run_fn()
        extra_ok, _ = _run_checks(extra, checks, stage="semantic")
        all_runs.append(extra_ok)
        log.info(f"Consensus run {i + 2}/{n_runs}: {len(extra_ok)} tasks")
        if run_callback:
            run_callback(i + 2, extra_ok)

    reference = all_runs[0]
    vote_counts = [1] * len(reference)

    for run in all_runs[1:]:
        for ref_idx, ref_task in enumerate(reference):
            ref_color = ref_task.get("object", "").lower()
            ref_bbox = ref_task.get("bbox", [])
            for task in run:
                same_color = task.get("object", "").lower() == ref_color
                iou = (
                    _bbox_iou(ref_bbox, task.get("bbox", []))
                    if len(ref_bbox) == 4 and len(task.get("bbox", [])) == 4
                    else 0.0
                )
                if same_color and iou >= CONSENSUS_IOU_THRESH:
                    vote_counts[ref_idx] += 1
                    break

    kept: list[dict] = []
    for task, votes in zip(reference, vote_counts):
        task["votes"] = votes
        if votes >= min_votes:
            kept.append(task)
        else:
            reason = (
                f"[semantic/consensus] only {votes}/{n_runs} runs agreed "
                f"(need {min_votes})"
            )
            log.warning(f"Task '{task.get('object')}' REJECTED — {reason}")
            consensus_rejected.append((task, reason))

    log.info(
        f"Consensus: {len(kept)}/{len(reference)} tasks kept "
        f"({n_runs} runs, min_votes={min_votes})"
    )

    return kept, schema_rejected + consensus_rejected


def validate_feasibility(
    tasks: list[dict],
    pipeline_node=None,
    container_positions: dict | None = None,
    skip_ik: bool = False,
    K: np.ndarray | None = None,
) -> tuple[list[dict], list[tuple]]:
    """Stage 2: validate physical feasibility of tasks that passed Stage 1.

    :param tasks: Tasks that passed :func:`validate_semantic`.
    :param pipeline_node: ``PipelineNode`` instance, or None to skip IK check.
    :param container_positions: Mapping of ``{marker_id: T_base_marker}``
        (4x4 numpy array) for container exclusion check.
    :param skip_ik: Skip the IK check (faster, useful for testing).
    :param K: 3x3 camera intrinsics matrix for cylinder size check.
    :returns: Tuple of ``(valid_tasks, rejected_tasks)`` where rejected is a
        list of ``(task, reason)`` pairs.
    :rtype: tuple[list[dict], list[tuple]]
    """
    checks = [
        ("depth",        lambda t: _check_depth(t)),
        ("aspect_ratio", lambda t: _check_bbox_aspect_ratio(t)),
        ("size",         lambda t: _check_cylinder_size(t, K)),
        ("workspace",    lambda t: _check_workspace(t)),
    ]

    if container_positions:
        checks.append(
            ("container", lambda t: _check_not_in_container(t, container_positions))
        )

    if not skip_ik:
        checks.append(("ik", lambda t: _check_ik(t, pipeline_node)))

    return _run_checks(tasks, checks, stage="feasibility")


# ──────────────────────────────────────────────────────────────────────────────
# Smoke test
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
    )

    IMAGE_SHAPE = (480, 640, 3)

    def make_task(**overrides):
        t = {
            "action": "pick_and_place",
            "object": "red cylinder",
            "bbox": [100, 100, 200, 200],
            "confidence": 0.9,
            "target": "red container",
            "pick_position_base": [-0.70, -0.30, 0.05],
            "depth_valid": True,
        }
        t.update(overrides)
        return t

    test_cases = [
        # Semantic gate tests
        ("valid task",         make_task(),                                           True),
        ("missing bbox",       {k: v for k, v in make_task().items() if k != "bbox"}, False),
        ("wrong action",       make_task(action="push"),                              False),
        ("low confidence",     make_task(confidence=0.3),                            False),
        ("bbox out of bounds", make_task(bbox=[-10, 0, 200, 200]),                   False),
        ("empty target",       make_task(target=""),                                 False),
        # Feasibility gate tests
        ("depth invalid",      make_task(depth_valid=False, pick_position_base=None), False),
        ("outside workspace z",make_task(pick_position_base=[-0.70, -0.30, 1.50]),  False),
        ("outside workspace xy",make_task(pick_position_base=[0.0, 0.0, 0.05]),     False),
    ]

    print(f"{'Test':<35} {'Expected':<10} {'Result':<10} {'Pass'}")
    print("-" * 70)
    all_passed = True
    for name, task, expected in test_cases:
        sem_ok, _ = validate_semantic([task], IMAGE_SHAPE)
        if sem_ok:
            feas_ok, _ = validate_feasibility(sem_ok, skip_ik=True)
            result = len(feas_ok) == 1
        else:
            result = False
        ok = result == expected
        all_passed = all_passed and ok
        print(f"{'✓' if ok else '✗'} {name:<33} {str(expected):<10} {str(result):<10}")

    print()
    print("✓ All tests passed" if all_passed else "✗ Some tests failed")