"""
File: vlm_server_openrouter.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Qwen2.5-VL-72B VLM server via OpenRouter API. Same HTTP interface as
vlm_server.py and vlm_server_gemini.py — drop-in replacement.

Runs on port 5002 by default so all three servers can run simultaneously.

Key advantages over vlm_server_gemini.py:

- Qwen2.5-VL was purpose-built for visual grounding → much better bboxes.
- Same coordinate system as local vlm_server.py: ``[x1, y1, x2, y2]`` pixels.
- No bbox conversion needed — same prompt format as local 7B model.
- ~6x cheaper than Gemini 2.5 Pro.

HTTP API (identical to vlm_server.py and vlm_server_gemini.py)
──────────────────────────────────────────────────────────────
``POST /parse``
    Request:  ``{ "image": "<base64>", "command": "<str>" }``
    Response: ``{ "success": bool, "tasks": [...], "raw_response": "<str>" }``

``GET /health``
    Returns ``{ "status": "ok", "model": "..." }`` when API key is configured.

Setup
─────
1. Create account at https://openrouter.ai
2. Go to https://openrouter.ai/keys → create API key.
3. Add credits (minimum ~$5).
4. ``pip install requests flask pillow opencv-python-headless``
5. Set ``OPENROUTER_API_KEY`` below or: ``export OPENROUTER_API_KEY=sk-or-...``
6. ``python3 vlm_server_openrouter.py``

Default port: 5002  (override: ``python3 vlm_server_openrouter.py --port 5003``)
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
from io import BytesIO

import cv2
import numpy as np
import requests as http_requests
from flask import Flask, jsonify, request
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Set your OpenRouter API key here OR export OPENROUTER_API_KEY=sk-or-... in shell.
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "your-API-key-here")

# Two-stage Task 2 inspection benefits substantially from the larger model —
# the 7B variant misses small defects (cam, groove, small holes) even when
# given an upscaled crop. Switch back to 7B for Task 1 cost-savings.
MODEL = "qwen/qwen2.5-vl-72b-instruct"
# MODEL = "qwen/qwen2.5-vl-7b-instruct"
DEFAULT_PORT = 5002
MAX_RETRIES = 3
REQUEST_TIMEOUT = 90  # [s]

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vlm_openrouter")

# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

# Identical to vlm_server.py (local Qwen) — same model family, same format.
# Qwen2.5-VL natively outputs pixel-coordinate bboxes [x1, y1, x2, y2].
# No conversion needed unlike Gemini.
#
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
# which gives the model enough resolution to see fine-grained defects.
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
3. D-SHAPE — ONE WHOLE SIDE of the cylinder is missing.
         Single test: trace the OUTER OUTLINE of the cylinder from above.
         Is it a complete, smooth circle? If ANY part of the outline is a
         STRAIGHT EDGE (a flat side) instead of a curve — even a small
         section — it is D-SHAPE. The flat side can be at ANY rotation
         (top, bottom, left, or right of the image).
         If the outline is anything other than a perfect circle, flag
         this defect. When in doubt, choose YES.
4. MISSING TOP ARC — there is an EDGE LINE crossing the top face of the
         cylinder.
         Single test: look at the top face. Is it one continuous, smooth
         flat surface, or is there a visible LINE / SEAM / EDGE running
         across it? The line typically runs THROUGH or NEAR the middle
         of the top face, often from one side of the rim toward or past
         the centre. It marks where part of the top has been cut away
         to a lower level.
         If you see any clear edge line crossing the top face, flag
         this defect. Often one side is also brighter than the other.
         When in doubt, choose YES.
5. GROOVE — a 5 mm deep linear channel cut across the middle of the top
         face, passing through the centre. Appears as a DARK straight
         line bisecting the top face — the darkness comes from the
         recessed channel, not from a height step.
         (If the line is not dark but instead separates two flat regions
         at different heights, it is MISSING TOP ARC, not GROOVE.)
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
         Be literal. If you are not sure, choose NO — EXCEPT for CAM,
         D-SHAPE, MISSING TOP ARC, and WRONG COLOUR, where any visible
         irregularity should be flagged as YES.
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
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────


def _parse_json(text: str) -> dict | None:
    """Extract and parse JSON from the model response text.

    Strips markdown fences if present and falls back to a regex search
    for a JSON object if direct parsing fails.

    :param text: Raw text response from the model.
    :returns: Parsed dict, or None if no valid JSON could be extracted.
    :rtype: dict | None
    """
    text = re.sub(r"```(?:json)?\s*", "", text).strip()
    text = re.sub(r"```\s*$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


def _validate_task(task: dict) -> tuple[bool, str]:
    """Validate a single task dict against the expected schema.

    Mirrors the validation logic in vlm_server.py. Normalises the
    ``confidence`` field in-place to the 0.0–1.0 range.

    :param task: Raw task dict from the model response.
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
        return False, f"Non-numeric bbox: {bbox}"

    conf = task.get("confidence", -1)
    if isinstance(conf, (int, float)):
        task["confidence"] = max(0.0, min(1.0, float(conf)))
    else:
        task["confidence"] = 0.5

    return True, "ok"


# ──────────────────────────────────────────────────────────────────────────────
# OpenRouter inference
# ──────────────────────────────────────────────────────────────────────────────


def call_qwen(pil_image: Image.Image, command: str) -> dict:
    """Send image and command to Qwen2.5-VL-72B via OpenRouter.

    Encodes the image as base64 JPEG, sends a chat completion request,
    and validates each returned task. Retries up to ``MAX_RETRIES`` times
    on JSON parse failure.

    :param pil_image: RGB PIL image to analyze.
    :param command: Natural language command string.
    :returns: Dict with keys ``success``, ``tasks``, ``error``, ``raw_response``.
    :rtype: dict
    """
    buf = BytesIO()
    pil_image.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()

    last_raw = ""
    prompt = command

    for attempt in range(MAX_RETRIES):
        if attempt > 0:
            log.warning(f"Retry {attempt}/{MAX_RETRIES}")
            prompt = command + RETRY_SUFFIX

        try:
            response = http_requests.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                                },
                                {"type": "text", "text": f"Command: {prompt}"},
                            ],
                        },
                    ],
                },
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            last_raw = raw
            log.info(f"Raw response: {raw[:300]}")

        except Exception as e:
            log.error(f"API error: {e}")
            return {"success": False, "tasks": [], "error": str(e), "raw_response": ""}

        parsed = _parse_json(raw)
        if parsed is None:
            log.warning(f"Attempt {attempt + 1}: could not parse JSON")
            continue

        tasks_raw = parsed.get("tasks", []) if isinstance(parsed, dict) else parsed
        if not isinstance(tasks_raw, list):
            log.warning(f"Attempt {attempt + 1}: 'tasks' not a list")
            continue

        valid: list[dict] = []
        invalid = 0
        for task in tasks_raw:
            ok, reason = _validate_task(task)
            if ok:
                valid.append(task)
            else:
                log.warning(f"Task rejected: {reason}")
                invalid += 1

        log.info(f"Attempt {attempt + 1}: {len(valid)} valid, {invalid} invalid tasks")

        if valid:
            error = f"{invalid} task(s) dropped" if invalid > 0 else None
            return {"success": True, "tasks": valid, "error": error, "raw_response": last_raw}

    return {
        "success": False,
        "tasks": [],
        "error": "No valid tasks after all retries",
        "raw_response": last_raw,
    }


def call_qwen_inspect(pil_image: Image.Image) -> dict:
    """Send a single cropped cylinder image for defect inspection.

    Uses the Stage-2 INSPECTION_PROMPT which drives the model through a
    per-defect checklist. Does not use tasks/bboxes — the caller has
    already localised the cylinder; this call only classifies its
    condition.

    :param pil_image: RGB PIL image of ONE cropped, upscaled cylinder.
    :returns: Dict with keys ``success``, ``condition``, ``defect_type``,
        ``confidence``, ``checks``, ``top_face_description``, ``error``,
        ``raw_response``. On failure, ``success`` is False and the other
        classification fields are None.
    :rtype: dict
    """
    buf = BytesIO()
    pil_image.save(buf, format="JPEG", quality=95)
    b64 = base64.b64encode(buf.getvalue()).decode()

    last_raw = ""
    prompt_suffix = ""

    for attempt in range(MAX_RETRIES):
        if attempt > 0:
            log.warning(f"Inspect retry {attempt}/{MAX_RETRIES}")
            prompt_suffix = RETRY_SUFFIX

        try:
            response = http_requests.post(
                OPENROUTER_URL,
                headers={
                    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": MODEL,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": INSPECTION_PROMPT},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                                },
                                {
                                    "type": "text",
                                    "text": (
                                        "Inspect this cylinder and output the "
                                        "JSON object described above."
                                        f"{prompt_suffix}"
                                    ),
                                },
                            ],
                        },
                    ],
                },
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            last_raw = raw
            log.info(f"Inspect raw: {raw[:300]}")
        except Exception as e:
            log.error(f"Inspect API error: {e}")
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

        parsed = _parse_json(raw)
        if parsed is None or not isinstance(parsed, dict):
            log.warning(f"Inspect attempt {attempt + 1}: could not parse JSON")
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
# Flask application
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """Return server status and active model name."""
    if OPENROUTER_API_KEY == "YOUR_API_KEY_HERE":
        return jsonify({"status": "error", "message": "API key not set"}), 503
    return jsonify({"status": "ok", "model": MODEL})


@app.route("/parse", methods=["POST"])
def parse():
    """Decode incoming image, call Qwen via OpenRouter, and return task list."""
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "tasks": [], "error": "No JSON body"}), 400

    img_b64 = data.get("image")
    command = data.get("command", "").strip()

    if not img_b64:
        return jsonify({"success": False, "tasks": [], "error": "Missing 'image'"}), 400
    if not command:
        return jsonify({"success": False, "tasks": [], "error": "Missing 'command'"}), 400

    try:
        img_bytes = base64.b64decode(img_b64)
        bgr_buf = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(bgr_buf, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_img)
    except Exception as e:
        return jsonify({"success": False, "tasks": [], "error": f"Image decode failed: {e}"}), 400

    log.info(f"Command: '{command}' | Image: {pil_image.size}")
    result = call_qwen(pil_image, command)
    log.info(f"Result: success={result['success']}, tasks={len(result['tasks'])}")

    status = 200 if result["success"] else (207 if result["tasks"] else 400)
    return jsonify(result), status


@app.route("/inspect", methods=["POST"])
def inspect():
    """Inspect a single cropped cylinder for surface defects.

    Stage-2 endpoint for two-stage Task 2 inspection. Expects a JSON body
    with a single ``image`` field (base64-encoded JPEG/PNG of one cropped
    cylinder). Returns ``condition``, ``defect_type``, and per-defect
    ``checks`` from the INSPECTION_PROMPT.
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "error": "No JSON body"}), 400

    img_b64 = data.get("image")
    if not img_b64:
        return jsonify({"success": False, "error": "Missing 'image'"}), 400

    try:
        img_bytes = base64.b64decode(img_b64)
        bgr_buf = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(bgr_buf, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_img)
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decode failed: {e}"}), 400

    log.info(f"Inspect | Image: {pil_image.size}")
    result = call_qwen_inspect(pil_image)
    log.info(
        f"Inspect result: success={result['success']}, "
        f"condition={result.get('condition')}, defect={result.get('defect_type')}"
    )

    status = 200 if result["success"] else 400
    return jsonify(result), status


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenRouter Qwen2.5-VL-72B VLM server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    if OPENROUTER_API_KEY == "YOUR_API_KEY_HERE":
        log.warning("OPENROUTER_API_KEY not set — export OPENROUTER_API_KEY=sk-or-...")
    else:
        log.info("OpenRouter API key configured")

    log.info(f"Starting Qwen2.5-VL-72B server on {args.host}:{args.port}")
    log.info(f"Model: {MODEL}")
    log.info("Local server  (Qwen-7B):  http://127.0.0.1:5000")
    log.info("Gemini server (Pro):      http://127.0.0.1:5001")
    log.info(f"This server   (Qwen-72B): http://127.0.0.1:{args.port}")

    app.run(host=args.host, port=args.port, debug=False)