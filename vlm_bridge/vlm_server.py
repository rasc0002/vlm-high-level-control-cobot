"""
File: vlm_server.py
Author: Raphael Schmidt
Date: 2026-03-11
────────────────────────────────────────────────────────────────────────────────
Production VLM server. Loads Qwen2.5-VL-7B and exposes a single HTTP
endpoint that accepts an image + natural language command and returns a
structured task list JSON.

The VLM is responsible ONLY for:

- Identifying manipulable objects in the scene.
- Understanding the command semantically.
- Outputting which objects to pick and where to place them.

Container matching (which ArUco marker = which container) is handled by
validator.py, not the VLM. The VLM describes placement targets in natural
language (e.g. "red container", "reject container") and the validator
resolves these to marker IDs.

HTTP API
────────
``POST /parse``
    Request JSON::

        { "image": "<base64>", "command": "sort all objects by color" }

    Response JSON (success)::

        {
            "success": true,
            "tasks": [
                {
                    "action": "pick_and_place",
                    "object": "red cylinder",
                    "bbox": [x1, y1, x2, y2],
                    "confidence": 0.92,
                    "target": "red container"
                }
            ],
            "raw_response": ""
        }

    Response JSON (failure)::

        {
            "success": false,
            "tasks": [],
            "error": "...",
            "raw_response": "..."
        }

``GET /health``
    Returns ``{ "status": "ok" }`` when the model is loaded and ready.

Usage
─────
Start server (venv is activated automatically)::

    python3 vlm_server.py

Default port: 5000  (override: ``python3 vlm_server.py --port 5001``)

Dependencies (in venv)::

    pip install flask transformers accelerate torch torchvision
    pip install qwen-vl-utils pillow
"""

from __future__ import annotations

import os
import sys

# ──────────────────────────────────────────────────────────────────────────────
# Venv bootstrap
# ──────────────────────────────────────────────────────────────────────────────

_VENV_PYTHON = "/home/rapha/thesis_ws/venv/bin/python"

# If not already running inside the project venv, re-exec with the correct
# interpreter. os.execv replaces the current process in-place (same PID) so
# no subprocess overhead and no double-logging.
if os.path.abspath(sys.executable) != os.path.abspath(_VENV_PYTHON):
    os.execv(_VENV_PYTHON, [_VENV_PYTHON] + sys.argv)


import argparse
import base64
import json
import logging
import re
import signal
import time
from io import BytesIO

from flask import Flask, jsonify, request
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vlm_server")

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_PORT = 5000
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
MAX_NEW_TOKENS = 1024
MAX_RETRIES = 3    # number of attempts to get valid JSON
TEMPERATURE = 0.1  # low temperature for deterministic structured output

# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

# Stage 1: cylinder localisation only (no defect detection)
# Defects are NOT inspected here — at the full-workspace resolution the model
# cannot reliably resolve fine surface features. Defect inspection is handled
# downstream by Stage 2 (the /inspect endpoint) on a cropped + upscaled image
# of each individual cylinder.
SYSTEM_PROMPT = """
You are a robotic vision system controlling a UR10e cobot arm.
Your sole responsibility is to LOCATE cylinders on the table and produce
structured pick-and-place commands. You do NOT inspect for defects — at this
camera distance the top-face details are too small to read reliably. A
separate downstream stage handles defect inspection on close-up crops, so
every cylinder you output is treated as "good" and routed by colour.

---
### SCENE CONTEXT
- The workspace is a flat table surface imaged at 640x480 pixels.
- Objects present: 3D-printed cylinders (red, blue, or green) and up to 3 containers,
  each marked with a small square color marker on top.
- The camera looks STRAIGHT DOWN onto the table. Cylinders appear as small colored
  circles (discs) — NOT elongated shapes.
- Expected cylinder size: roughly 50-80 px wide in the 640x480 image.
- No other cylinder colors exist — ignore anything that is not red, blue, or green.

---
### STEP 1 — PARSE THE COMMAND FIRST
Before looking at the image, parse the command:
- Is it a valid pick-and-place instruction? (e.g. "sort all red cylinders",
  "move blue ones", "sort by color", "sort by color and reject defects")
- If the command is nonsense, unclear, unrelated to pick-and-place, or contains no
  recognizable color or action -> set "valid_command": false and return {"tasks": []}.
- Which colors are relevant? Only process cylinders whose color is mentioned,
  OR all colors if the command says "all", "everything", or otherwise does not
  restrict to specific colors.
- Mentions of inspecting, rejecting, or defects do NOT change your output. They
  are handled by a downstream inspection stage. Always produce colour-based
  routing here, regardless of whether the command mentions defects.

Examples of VALID commands (all produce colour-based routing here):
  "sort all red cylinders"                            -> red only
  "move everything to containers"                     -> all colours
  "sort all objects by color and reject any defects"  -> all colours
  "inspect all parts and sort the good ones by color" -> all colours

Examples of INVALID commands (return {"tasks": []}):
  "hello", "what do you see?", "banana", "run diagnostics", ""

---
### STEP 2 — SCAN THE IMAGE
Only after confirming a valid command:
1. Scan the ENTIRE image from left to right, top to bottom.
2. Count and locate EVERY cylinder of the relevant color(s).
3. For each cylinder, locate its center first, then draw a TIGHT bounding box
   around the colored disc — exclude table, shadow, and surrounding area.
   The box should be nearly square (cylinders viewed from above are circular).

---
### ROUTING (colour only — no defect logic)
Every cylinder you detect goes to its matching colour container:
  red cylinder   -> "red container"
  blue cylinder  -> "blue container"
  green cylinder -> "green container"

You MUST always set:
  "condition":   "good"
  "defect_type": null

The downstream inspection stage may later re-route a cylinder to "reject
container" if it detects a defect. That is not your concern.

---
### CONSTRAINTS
- ONLY output tasks for colors the command explicitly mentions (or all, if unspecific).
- Every individual cylinder gets its own task entry.
- Do NOT guess an unidentifiable color — set confidence below 0.5 instead.
- If a cylinder is partially occluded but color is identifiable, include it.
- If no relevant cylinders are found, return {"tasks": []}.
- Do NOT output any explanation, markdown, or code fences — only valid JSON.

---
### OUTPUT FORMAT

"command_interpretation": {
  "valid_command": <bool>,
  "relevant_colors": ["red", "blue", "green"] or subset or [],
  "understood_as": "<str>"
},
"found_cylinders": { "red": <int>, "blue": <int>, "green": <int> },
"tasks": [
  {
    "action": "pick_and_place",
    "object": "<color> cylinder",
    "bbox": [x1, y1, x2, y2],
    "confidence": <0.0 to 1.0>,
    "condition": "good",
    "defect_type": null,
    "target": "<color> container"
  }
]

If valid_command is false -> tasks MUST be [].
The number of tasks MUST match the sum of found_cylinders counts.
"condition" MUST be "good" and "defect_type" MUST be null in every task.

Field definitions:
- bbox: pixel coordinates [x1, y1, x2, y2] in the 640x480 image — TIGHT around the disc
- confidence: 0.9-1.0 fully visible | 0.6-0.8 partially occluded | 0.3-0.5 ambiguous
- target: "red container", "blue container", or "green container" — matching the cylinder colour
"""

RETRY_SUFFIX = (
    "\n\nIMPORTANT: Your previous response was not valid JSON. "
    "Respond with ONLY the JSON object, no other text, no markdown fences."
)

# ──────────────────────────────────────────────────────────────────────────────
# Stage-2 inspection prompt — used by the /inspect endpoint when the pipeline's
# two-stage inspection toggle is ON. Receives a single cropped + upscaled
# cylinder image (typically ~512 px) rather than the full workspace scene,
# which gives the model enough effective resolution to see fine-grained defects.
# ──────────────────────────────────────────────────────────────────────────────
INSPECTION_PROMPT = """
You are a quality-control vision system. Inspect exactly ONE cylinder shown
in the image you are given. The image is a cropped, upscaled view of a single
cylinder — the top face fills most of the image. You must check for ALL SIX
defect types AND decide the target container according to the routing rule.

### DEFECT TYPES (every one is visible top-down — check ALL SIX)
1. CAM — a small raised cylindrical bump sitting on top of the top face,
         appears as a smaller secondary disc protruding from the flat top.
         CAM is often small and LOW-CONTRAST — the bump is usually the same
         colour as the cylinder (3D-printed from the same material), so
         look for any circular outline, subtle shading change, or
         non-uniform region in the centre of the top face. If the top is
         not perfectly flat and uniform, treat it as defective.
2. HOLE — a vertical through-hole along the cylinder axis, appears as a
         dark circular cavity in the centre of the top face.
3. D-SHAPE — a vertical planar cut goes ALL THE WAY through the cylinder
         (from the top face down through the full body), slicing off an
         entire slab from one side.
         Primary visual cue: the OUTER SILHOUETTE of the cylinder, viewed
         from above, is NO LONGER a full circle. One section of the
         perimeter is replaced by a STRAIGHT EDGE (a chord); the rest is
         the original circular arc — together they form the shape of
         the letter "D".
         The flat side can be at ANY rotation around the cylinder
         (pointing toward any side of the image) and the chord can take
         a small or large fraction of the diameter.
         How to tell apart from MISSING TOP ARC: the cut here goes
         through the FULL HEIGHT, so the body itself is shorter on the
         cut side — there is NO cylinder material under the chord, and
         the table is visible immediately next to it.
4. MISSING TOP ARC — a wedge-shaped piece (like a slice of pie) is cut
         out of the TOP of the cylinder only. The body underneath the
         top is intact and remains a full circle.
         Primary visual cues:
         (a) the TOP FACE shows TWO HEIGHT LEVELS — the original flat
             top, and a lower recessed surface where the wedge was cut
             away;
         (b) one or two SHARP EDGE LINES run across the top face from
             roughly the centre outward to the rim, marking the sides
             of the missing wedge;
         (c) the rim shows a NOTCH where the wedge reaches it, even if
             the notch is shallow.
         How to tell apart from D-SHAPE: the OUTER SILHOUETTE of the
         cylinder, viewed from above, is STILL a FULL CIRCLE (the body
         is intact); only the upper surface is altered. If you see edge
         lines crossing the top face but the cylinder's outline is a
         complete circle, it is MISSING TOP ARC — not D-SHAPE.
5. GROOVE — a 5 mm deep linear channel cut across the middle of the top
         face, passing through the centre. Appears as a dark straight
         line bisecting the top face.
6. WRONG COLOUR — the top face should be ONE uniform colour (pure red,
         pure blue, or pure green). If the top face shows any foreign
         colour — a patch, streak, smudge, discolouration, or mottling
         of a different colour than the rest of the cylinder — it is
         defective. Uniform lighting gradients from the camera do not
         count as wrong colour; the patch must be a localised region of
         a clearly different colour.

### PROCEDURE (follow every step, do not skip)
Step A — Identify the cylinder's primary colour (red, blue, or green) and
         describe the top face in one short sentence. What colour is it,
         is the outline a full circle or not, is the surface uniform?
Step B — For each of the SIX defect types, answer yes or no independently.
         Be literal. If you are not sure, choose no — except for CAM and
         WRONG COLOUR, where any visible irregularity should be flagged.
Step C — Final classification:
         - "good"      if all six answers are no.
         - "defective" if one or more answers are yes.
         - If classification is "defective", set defect_type to the single
           most prominent defect found.
Step D — Decide the target container according to the routing solution:
         - good       -> "<color> container" matching the cylinder's primary
                         colour from Step A (e.g. red cylinder -> "red container").
         - defective  -> "reject container" regardless of colour.

### OUTPUT — JSON only, no prose, no code fences
{
  "top_face_description": "<one short sentence>",
  "color":         "red" | "blue" | "green",
  "checks": {
    "cam":              <bool>,
    "hole":             <bool>,
    "d_shape":          <bool>,
    "missing_top_arc":  <bool>,
    "groove":           <bool>,
    "wrong_color":      <bool>
  },
  "condition":   "good" | "defective",
  "defect_type": "cam" | "hole" | "d_shape" | "missing_top_arc" | "groove" | "wrong_color" | null,
  "target":      "red container" | "blue container" | "green container" | "reject container",
  "confidence":  <0.0 to 1.0>
}

Routing self-check before you emit JSON:
- If condition == "good"      -> target MUST equal "<color> container" using
                                  the colour from Step A.
- If condition == "defective" -> target MUST equal "reject container".
"""

# ──────────────────────────────────────────────────────────────────────────────
# Flask application + model state
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
model = None
processor = None

# ──────────────────────────────────────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────────────────────────────────────


def load_model() -> None:
    """Load Qwen2.5-VL-7B-Instruct with 4-bit quantization.

    Sets the module-level ``model`` and ``processor`` globals.
    SIGINT is temporarily ignored during loading to prevent WSL / Cursor IDE
    from injecting stray ``^C`` signals into the long-running import chain.

    :raises RuntimeError: Propagates any exception from the transformers library.
    """
    global model, processor

    log.info(f"Loading {MODEL_NAME} ...")
    t0 = time.time()

    # Shield the heavy import + weight-load phase against stray SIGINT signals.
    # Cursor IDE on WSL is known to inject ^C automatically during long imports.
    # SIGINT is restored to default behaviour as soon as loading finishes.
    original_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)

    try:
        # Heavy ML imports kept deferred — only needed when server starts.
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        processor = AutoProcessor.from_pretrained(
            MODEL_NAME,
            trust_remote_code=True,
        )

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        model.eval()
        log.info(f"Model loaded in {time.time() - t0:.1f}s")

    except Exception as e:
        log.error(f"Failed to load model: {e}")
        raise

    finally:
        # Always restore SIGINT so Ctrl+C works normally during inference.
        signal.signal(signal.SIGINT, original_sigint)


# ──────────────────────────────────────────────────────────────────────────────
# Image helpers
# ──────────────────────────────────────────────────────────────────────────────


def _decode_image(b64_string: str) -> Image.Image:
    """Decode a base64 image string to a PIL Image in RGB mode.

    :param b64_string: Base64-encoded image bytes.
    :returns: PIL Image in RGB mode.
    :rtype: Image.Image
    """
    data = base64.b64decode(b64_string)
    img = Image.open(BytesIO(data))
    return img.convert("RGB")


def _pil_to_b64(img: Image.Image) -> str:
    """Encode a PIL Image to a base64 JPEG string.

    :param img: PIL Image to encode.
    :returns: Base64-encoded JPEG string.
    :rtype: str
    """
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


# ──────────────────────────────────────────────────────────────────────────────
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────


def _extract_json(text: str) -> dict | None:
    """Extract and parse a JSON object from a VLM response string.

    Handles cases where the model wraps output in markdown fences.

    :param text: Raw text output from the VLM.
    :returns: Parsed dict, or None if no valid JSON could be extracted.
    :rtype: dict | None
    """
    text = re.sub(r"```(?:json)?", "", text).strip()
    text = text.strip("`").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _validate_task(task: dict) -> tuple[bool, str]:
    """Validate a single task dict against the expected schema.

    Normalises the ``confidence`` field in-place to the 0.0–1.0 range
    instead of rejecting tasks with out-of-range values.

    :param task: Raw task dict from the parsed VLM response.
    :returns: Tuple of ``(is_valid, reason)`` where ``reason`` is ``"ok"``
        on success or a descriptive error string on failure.
    :rtype: tuple[bool, str]
    """
    for field in ("action", "object", "bbox", "confidence", "target"):
        if field not in task:
            return False, f"Missing field: {field}"

    if task["action"] != "pick_and_place":
        return False, f"Unknown action: {task['action']}"

    bbox = task["bbox"]
    if not isinstance(bbox, list) or len(bbox) != 4:
        return False, "bbox must be [x1, y1, x2, y2]"

    try:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if x2 <= x1 or y2 <= y1:
            return False, f"Invalid bbox dimensions: {bbox}"
    except (TypeError, ValueError):
        return False, f"Non-numeric bbox values: {bbox}"

    conf = task.get("confidence", -1)
    if not isinstance(conf, (int, float)) or not (0.0 <= conf <= 1.0):
        task["confidence"] = (
            max(0.0, min(1.0, float(conf))) if isinstance(conf, (int, float)) else 0.5
        )

    if not isinstance(task.get("object", ""), str) or not task["object"].strip():
        return False, "object field must be non-empty string"

    if not isinstance(task.get("target", ""), str) or not task["target"].strip():
        return False, "target field must be non-empty string"

    return True, "ok"


# ──────────────────────────────────────────────────────────────────────────────
# VLM inference
# ──────────────────────────────────────────────────────────────────────────────


def _run_inference(pil_image: Image.Image, command: str, attempt: int = 0) -> str:
    """Run Qwen2.5-VL inference and return the raw text output.

    :param pil_image: RGB PIL image to send to the model.
    :param command: Natural language command string.
    :param attempt: Retry attempt index; appends ``RETRY_SUFFIX`` when > 0.
    :returns: Raw decoded text output from the model.
    :rtype: str
    """
    import torch  # deferred — heavy dependency only needed at inference time

    user_text = f"Command: {command}"
    if attempt > 0:
        user_text += RETRY_SUFFIX

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": user_text},
            ],
        },
    ]

    text_input = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text_input],
        images=[pil_image],
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
        )

    input_len = inputs["input_ids"].shape[1]
    output_ids = output_ids[:, input_len:]
    return processor.decode(output_ids[0], skip_special_tokens=True)


# ──────────────────────────────────────────────────────────────────────────────
# Parse pipeline
# ──────────────────────────────────────────────────────────────────────────────


def parse_command(pil_image: Image.Image, command: str) -> dict:
    """Run VLM inference with retries and return a structured response dict.

    On each attempt:

    1. Run inference via ``_run_inference``.
    2. Parse JSON from the raw output.
    3. Validate each task — collect valid ones.
    4. If no valid tasks and retries remain, try again.

    :param pil_image: RGB PIL image to analyze.
    :param command: Natural language command string.
    :returns: Dict with keys ``success``, ``tasks``, ``error``, ``raw_response``.
    :rtype: dict
    """
    last_raw = ""
    all_valid: list[dict] = []
    error_msg: str | None = None

    for attempt in range(MAX_RETRIES):
        log.info(f"Inference attempt {attempt + 1}/{MAX_RETRIES}")
        t0 = time.time()

        raw = _run_inference(pil_image, command, attempt=attempt)
        last_raw = raw
        log.info(f"Inference took {time.time() - t0:.1f}s")
        log.info(f"Raw VLM output: {raw[:500]}")

        parsed = _extract_json(raw)

        if parsed is None:
            log.warning(f"Attempt {attempt + 1}: could not extract JSON from response")
            error_msg = "VLM did not return valid JSON"
            continue

        tasks_raw = parsed if isinstance(parsed, list) else parsed.get("tasks", [])
        if not isinstance(tasks_raw, list):
            log.warning(f"Attempt {attempt + 1}: 'tasks' is not a list")
            error_msg = "'tasks' field is not a list"
            continue

        valid_tasks: list[dict] = []
        invalid_count = 0
        for task in tasks_raw:
            ok, reason = _validate_task(task)
            if ok:
                valid_tasks.append(task)
            else:
                log.warning(f"Task validation failed: {reason} — task: {task}")
                invalid_count += 1

        log.info(f"Attempt {attempt + 1}: {len(valid_tasks)} valid tasks, {invalid_count} invalid")

        if valid_tasks:
            all_valid = valid_tasks
            error_msg = (
                f"{invalid_count} task(s) had validation errors and were dropped"
                if invalid_count > 0
                else None
            )
            break

        error_msg = f"All {len(tasks_raw)} tasks failed validation"

    if all_valid:
        return {
            "success": True,
            "tasks": all_valid,
            "error": error_msg,
            "raw_response": last_raw,
        }

    return {
        "success": False,
        "tasks": [],
        "error": error_msg or "No valid tasks after all retries",
        "raw_response": last_raw,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stage-2 inspection
# ──────────────────────────────────────────────────────────────────────────────


def _run_inspect_inference(pil_image: Image.Image, attempt: int = 0) -> str:
    """Run Qwen2.5-VL inference using the Stage-2 INSPECTION_PROMPT.

    :param pil_image: Cropped, upscaled RGB PIL image of ONE cylinder.
    :param attempt: Retry attempt index; appends ``RETRY_SUFFIX`` when > 0.
    :returns: Raw decoded text output from the model.
    :rtype: str
    """
    import torch  # deferred — heavy dependency only needed at inference time

    user_text = "Inspect this cylinder and output the JSON object described above."
    if attempt > 0:
        user_text += RETRY_SUFFIX

    messages = [
        {"role": "system", "content": INSPECTION_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_image},
                {"type": "text", "text": user_text},
            ],
        },
    ]

    text_input = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text_input],
        images=[pil_image],
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
        )

    input_len = inputs["input_ids"].shape[1]
    output_ids = output_ids[:, input_len:]
    return processor.decode(output_ids[0], skip_special_tokens=True)


def inspect_cylinder(pil_image: Image.Image) -> dict:
    """Inspect a single cropped cylinder image for defects.

    Uses INSPECTION_PROMPT and retries up to ``MAX_RETRIES`` times if the
    model output cannot be parsed.

    :param pil_image: Cropped + upscaled RGB PIL image of one cylinder.
    :returns: Dict with keys ``success``, ``condition``, ``defect_type``,
        ``confidence``, ``checks``, ``top_face_description``, ``error``,
        ``raw_response``.
    :rtype: dict
    """
    last_raw = ""

    for attempt in range(MAX_RETRIES):
        try:
            raw = _run_inspect_inference(pil_image, attempt=attempt)
        except Exception as e:
            log.error(f"Inspect inference error: {e}")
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

        last_raw = raw
        log.info(f"Inspect raw (attempt {attempt + 1}): {raw[:300]}")

        parsed = _extract_json(raw)
        if parsed is None or not isinstance(parsed, dict):
            log.warning(f"Inspect attempt {attempt + 1}: JSON parse failed")
            continue

        condition = parsed.get("condition")
        if condition not in ("good", "defective"):
            log.warning(f"Inspect attempt {attempt + 1}: bad condition '{condition}'")
            continue

        defect_type = parsed.get("defect_type")
        if condition == "good":
            defect_type = None
        elif defect_type not in (
            "cam", "hole", "d_shape", "missing_top_arc", "groove", "wrong_color"
        ):
            log.warning(
                f"Inspect attempt {attempt + 1}: invalid defect_type "
                f"'{defect_type}' — forcing 'unknown'"
            )
            defect_type = "unknown"

        conf = parsed.get("confidence", 0.5)
        if not isinstance(conf, (int, float)):
            conf = 0.5
        conf = max(0.0, min(1.0, float(conf)))

        return {
            "success": True,
            "condition": condition,
            "defect_type": defect_type,
            "confidence": conf,
            "checks": parsed.get("checks"),
            "top_face_description": parsed.get("top_face_description"),
            "error": None,
            "raw_response": last_raw,
        }

    return {
        "success": False,
        "condition": None,
        "defect_type": None,
        "confidence": None,
        "checks": None,
        "top_face_description": None,
        "error": "No valid inspection after all retries",
        "raw_response": last_raw,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Flask routes
# ──────────────────────────────────────────────────────────────────────────────


@app.route("/health", methods=["GET"])
def health():
    """Return server status; 503 while the model is still loading."""
    if model is None:
        return jsonify({"status": "loading"}), 503
    return jsonify({"status": "ok", "model": MODEL_NAME})


@app.route("/parse", methods=["POST"])
def parse():
    """Accept image and command, run VLM inference, return task list JSON."""
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"success": False, "error": "Invalid JSON body"}), 400

    b64_image = data.get("image")
    command = data.get("command", "").strip()

    if not b64_image:
        return jsonify({"success": False, "error": "Missing 'image' field"}), 400
    if not command:
        return jsonify({"success": False, "error": "Missing 'command' field"}), 400

    try:
        pil_image = _decode_image(b64_image)
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decode failed: {e}"}), 400

    log.info(f"Received command: '{command}' | Image: {pil_image.size}")

    result = parse_command(pil_image, command)

    log.info(f"Result: success={result['success']}, tasks={len(result['tasks'])}")
    return jsonify(result), 200 if result["success"] else 207


@app.route("/inspect", methods=["POST"])
def inspect():
    """Inspect a single cropped cylinder for surface defects.

    Stage-2 endpoint for two-stage Task 2 inspection. Expects a JSON body
    with a single ``image`` field (base64-encoded JPEG/PNG of one cropped,
    upscaled cylinder). Returns ``condition``, ``defect_type``, and
    per-defect ``checks`` from the INSPECTION_PROMPT.
    """
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"success": False, "error": "Invalid JSON body"}), 400

    b64_image = data.get("image")
    if not b64_image:
        return jsonify({"success": False, "error": "Missing 'image' field"}), 400

    if model is None:
        return jsonify({"success": False, "error": "Model still loading"}), 503

    try:
        pil_image = _decode_image(b64_image)
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decode failed: {e}"}), 400

    log.info(f"Inspect | Image: {pil_image.size}")

    result = inspect_cylinder(pil_image)

    log.info(
        f"Inspect result: success={result['success']}, "
        f"condition={result.get('condition')}, defect={result.get('defect_type')}"
    )
    return jsonify(result), 200 if result["success"] else 400


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local Qwen2.5-VL-7B VLM server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    load_model()

    log.info(f"Starting VLM server on {args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=False)