"""
File: vlm_server_gemini.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Gemini 2.5 Pro VLM server. Same HTTP interface as vlm_server.py so
vlm_client.py works unchanged. Runs on port 5001 by default so both
servers can run simultaneously.

Key differences from the local server:

- No model loading — one API call per request.
- Gemini returns bboxes in ``[y1, x1, y2, x2]`` normalized 0–1000 scale,
  converted to ``[x1, y1, x2, y2]`` pixel values before returning.
- Supports thinking tokens (Gemini 2.5 Pro reasons before answering).

HTTP API (identical to vlm_server.py)
──────────────────────────────────────
``POST /parse``
    Request:  ``{ "image": "<base64>", "command": "<str>" }``
    Response: ``{ "success": bool, "tasks": [...], "raw_response": "<str>" }``

``GET /health``
    Returns ``{ "status": "ok" }`` when API key is configured.

Setup
─────
1. ``pip install google-genai --break-system-packages``
2. Set ``GEMINI_API_KEY`` in this file or as environment variable.
3. ``python3 vlm_server_gemini.py``

Key and cost management
───────────────────────
https://aistudio.google.com/api-keys
https://console.cloud.google.com/billing/

Default port: 5001  (override: ``python3 vlm_server_gemini.py --port 5002``)

Dependencies::

    pip install flask google-genai pillow opencv-contrib-python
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
from flask import Flask, jsonify, request
from PIL import Image

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None        # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

# Set your Gemini API key here OR export GEMINI_API_KEY=<key> in your shell.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "your-API-key-here")

# Switch to "gemini-2.5-pro" for higher accuracy at increased cost.
GEMINI_MODEL = "gemini-2.5-flash"

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vlm_gemini")

# ──────────────────────────────────────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────────────────────────────────────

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
- Expected cylinder size: roughly 80-130 units across in the 0-1000 scale
  (approx 50-80 px wide in the original image). Reject any bbox wider than 250 units.
- No other cylinder colors exist — ignore anything that is not red, blue, or green.

---
### COMMAND PARSING
Before scanning, parse the command:
- Mentions of inspecting, rejecting, or defects do NOT change your output —
  they are handled by a downstream inspection stage. Always produce
  colour-based routing here, regardless of whether the command mentions defects.
- Determine which colours are relevant: only the colours mentioned, OR all
  three colours if the command says "all", "everything", or otherwise does
  not restrict to specific colours.

Examples (all produce colour-based routing here):
  "sort all red cylinders"                            -> red only
  "move everything to containers"                     -> all colours
  "sort all objects by color and reject any defects"  -> all colours
  "inspect all parts and sort the good ones by color" -> all colours

---
### TASK
Given an RGB image and a natural language command:
1. Scan the ENTIRE image systematically from left to right, top to bottom.
2. For each cylinder found, locate its CENTER POINT first (cx, cy in 0-1000 scale).
3. Draw a TIGHT bounding box around the colored disc only — exclude table, shadow,
   and any surrounding area. The box should be nearly square (cylinders are circular).
4. Map each cylinder to its matching colour container (red/blue/green container).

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
- Only output tasks for cylinders relevant to the command.
- Every individual cylinder gets its own separate task entry.
- Do NOT stop after finding one cylinder per color.
- Do NOT guess an unidentifiable color — set confidence below 0.5 instead.
- If a cylinder is partially occluded but color is identifiable, include it.
- If no relevant cylinders are found, return {"tasks": []}.
- Do NOT output any explanation, markdown, or code fences — only valid JSON.

---
### OUTPUT FORMAT
You MUST fill in the scratchpad first — it forces careful localization before writing tasks.

"scratchpad": [
  { "color": "", "center": [cy, cx], "estimated_radius": <int> }
],
"found_cylinders": { "red": <int>, "blue": <int>, "green": <int> },
"tasks": [
  {
    "action": "pick_and_place",
    "object": "<color> cylinder",
    "bbox": [y1, x1, y2, x2],
    "confidence": <0.0 to 1.0>,
    "condition": "good",
    "defect_type": null,
    "target": "<color> container"
  }
]

IMPORTANT bbox rules:
- bbox MUST be derived from the scratchpad center +/- radius:
  y1 = center[0] - radius, x1 = center[1] - radius,
  y2 = center[0] + radius, x2 = center[1] + radius
- bbox should be TIGHT around the visible colored area only
- bbox must be nearly square (width ~= height +/- 20%)
- The number of tasks MUST match the total count in found_cylinders.

"condition" MUST be "good" and "defect_type" MUST be null in every task.

Field definitions:
- object: one of "red cylinder", "blue cylinder", "green cylinder"
- bbox: [y1, x1, y2, x2] in 0-1000 scale (Gemini native format)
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
# Private helpers
# ──────────────────────────────────────────────────────────────────────────────


def _get_client():
    """Initialise and return the Gemini API client.

    :returns: Authenticated ``genai.Client`` instance.
    :raises SystemExit: If ``google-genai`` is not installed.
    """
    if genai is None:
        log.error("google-genai not installed. Run: pip install google-genai")
        sys.exit(1)
    return genai.Client(api_key=GEMINI_API_KEY)


def _convert_bbox(gemini_bbox: list, img_w: int, img_h: int) -> list:
    """Convert Gemini native bbox format to pipeline pixel format.

    Gemini returns ``[y1, x1, y2, x2]`` normalised on a 0–1000 scale.
    The pipeline expects ``[x1, y1, x2, y2]`` in pixels.

    :param gemini_bbox: Bounding box as ``[y1, x1, y2, x2]`` in 0–1000 scale.
    :param img_w: Image width in pixels.
    :param img_h: Image height in pixels.
    :returns: Bounding box as ``[x1, y1, x2, y2]`` in pixels.
    :rtype: list
    """
    y1_n, x1_n, y2_n, x2_n = gemini_bbox
    x1 = int(x1_n / 1000 * img_w)
    y1 = int(y1_n / 1000 * img_h)
    x2 = int(x2_n / 1000 * img_w)
    y2 = int(y2_n / 1000 * img_h)
    return [x1, y1, x2, y2]


def _parse_json(text: str) -> dict | None:
    """Extract and parse JSON from the model response text.

    Strips markdown fences if present and falls back to a regex search
    for a JSON object if direct parsing fails.

    :param text: Raw text response from the model.
    :returns: Parsed dict, or None if no valid JSON could be extracted.
    :rtype: dict | None
    """
    text = text.strip()
    text = re.sub(r"```(?:json)?\s*", "", text)
    text = re.sub(r"```\s*$", "", text)
    text = text.strip()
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


# ──────────────────────────────────────────────────────────────────────────────
# Gemini inference
# ──────────────────────────────────────────────────────────────────────────────


def call_gemini(
    pil_image: Image.Image,
    command: str,
    max_retries: int = 2,
) -> dict:
    """Send image and command to Gemini and return a parsed task dict.

    Handles:

    - Bbox format conversion (``[y1, x1, y2, x2]`` → ``[x1, y1, x2, y2]`` pixels).
    - JSON parsing with automatic retry on malformed responses.
    - Confidence normalisation (Gemini may output 0–100 scale).

    :param pil_image: RGB PIL image to analyze.
    :param command: Natural language command string.
    :param max_retries: Number of retry attempts on JSON parse failure.
    :returns: Dict with keys ``success``, ``tasks``, ``error``, ``raw_response``.
    :rtype: dict
    """
    if genai_types is None:
        return {
            "success": False,
            "tasks": [],
            "error": "google-genai not installed.",
            "raw_response": "",
        }

    client = _get_client()
    img_w, img_h = pil_image.size

    buf = BytesIO()
    pil_image.save(buf, format="JPEG", quality=90)
    img_bytes = buf.getvalue()

    prompt = f"{SYSTEM_PROMPT}\n\nUser command: {command}"
    raw_response = ""

    for attempt in range(max_retries + 1):
        if attempt > 0:
            log.warning(f"Retry {attempt}/{max_retries} — previous response not valid JSON")
            prompt = prompt + RETRY_SUFFIX

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    genai_types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=genai_types.GenerateContentConfig(
                    temperature=0.1,
                    thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
                ),
            )

            # Gemini 2.5 Pro (thinking model) may return multiple parts:
            # thought parts + actual response parts. Only keep non-thought text.
            raw_response = ""
            try:
                raw_response = response.text or ""
            except Exception:
                pass

            if not raw_response:
                try:
                    for candidate in response.candidates:
                        for part in candidate.content.parts:
                            if getattr(part, "thought", False):
                                continue
                            if hasattr(part, "text") and part.text:
                                raw_response += part.text
                except Exception as e:
                    log.warning(f"Could not extract text from parts: {e}")

            if not raw_response:
                log.error("Gemini returned empty response")
                log.debug(f"Full response object: {response}")
                continue

            log.info(
                f"Gemini raw response ({len(raw_response)} chars): "
                f"{raw_response[:200]}..."
            )

        except Exception as e:
            log.error(f"Gemini API error: {e}")
            return {
                "success": False,
                "tasks": [],
                "error": str(e),
                "raw_response": "",
            }

        parsed = _parse_json(raw_response)
        if parsed is None:
            continue

        tasks = parsed.get("tasks", [])
        if not isinstance(tasks, list):
            continue

        processed: list[dict] = []
        for t in tasks:
            if not isinstance(t, dict):
                continue

            bbox = t.get("bbox", [])
            if isinstance(bbox, list) and len(bbox) == 4:
                # Gemini 2.5 Pro always returns [y1, x1, y2, x2] on 0–1000 scale.
                bbox = _convert_bbox(bbox, img_w, img_h)
                t["bbox"] = bbox

            conf = t.get("confidence", 0.9)
            if isinstance(conf, (int, float)) and conf > 1.0:
                conf = conf / 100.0
            t["confidence"] = float(conf)

            t.setdefault("action", "pick_and_place")
            processed.append(t)

        log.info(f"Gemini parsed {len(processed)} task(s)")
        return {
            "success": True,
            "tasks": processed,
            "error": None,
            "raw_response": raw_response,
        }

    return {
        "success": False,
        "tasks": [],
        "error": "Failed to parse valid JSON after retries",
        "raw_response": raw_response,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Stage-2 inspection
# ──────────────────────────────────────────────────────────────────────────────


def call_gemini_inspect(
    pil_image: Image.Image,
    max_retries: int = 2,
) -> dict:
    """Send a single cropped cylinder to Gemini for defect inspection.

    Stage-2 call using ``INSPECTION_PROMPT``. Does not use tasks/bboxes —
    the caller has already localised the cylinder; this call only
    classifies its condition.

    :param pil_image: RGB PIL image of ONE cropped, upscaled cylinder.
    :param max_retries: Retry attempts on JSON parse failure.
    :returns: Dict with keys ``success``, ``condition``, ``defect_type``,
        ``confidence``, ``checks``, ``top_face_description``, ``error``,
        ``raw_response``.
    :rtype: dict
    """
    if genai_types is None:
        return {
            "success": False,
            "condition": None,
            "defect_type": None,
            "confidence": None,
            "checks": None,
            "top_face_description": None,
            "error": "google-genai not installed.",
            "raw_response": "",
        }

    client = _get_client()

    buf = BytesIO()
    pil_image.save(buf, format="JPEG", quality=95)
    img_bytes = buf.getvalue()

    prompt = (
        f"{INSPECTION_PROMPT}\n\n"
        "Inspect the cylinder in this image and output the JSON object "
        "described above."
    )
    raw_response = ""

    for attempt in range(max_retries + 1):
        if attempt > 0:
            log.warning(f"Inspect retry {attempt}/{max_retries}")
            prompt = prompt + RETRY_SUFFIX

        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[
                    genai_types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=genai_types.GenerateContentConfig(
                    temperature=0.1,
                    thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
                ),
            )

            raw_response = ""
            try:
                raw_response = response.text or ""
            except Exception:
                pass

            if not raw_response:
                try:
                    for candidate in response.candidates:
                        for part in candidate.content.parts:
                            if getattr(part, "thought", False):
                                continue
                            if hasattr(part, "text") and part.text:
                                raw_response += part.text
                except Exception as e:
                    log.warning(f"Inspect: could not extract text from parts: {e}")

            if not raw_response:
                log.error("Gemini inspect returned empty response")
                continue

            log.info(f"Gemini inspect raw ({len(raw_response)} chars): {raw_response[:200]}")

        except Exception as e:
            log.error(f"Gemini inspect API error: {e}")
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

        parsed = _parse_json(raw_response)
        if parsed is None or not isinstance(parsed, dict):
            continue

        condition = parsed.get("condition")
        if condition not in ("good", "defective"):
            log.warning(f"Inspect bad condition '{condition}'")
            continue

        defect_type = parsed.get("defect_type")
        if condition == "good":
            defect_type = None
        elif defect_type not in (
            "cam", "hole", "d_shape", "missing_top_arc", "groove", "wrong_color"
        ):
            log.warning(f"Inspect invalid defect_type '{defect_type}' — forcing 'unknown'")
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
            "raw_response": raw_response,
        }

    return {
        "success": False,
        "condition": None,
        "defect_type": None,
        "confidence": None,
        "checks": None,
        "top_face_description": None,
        "error": "Failed to parse valid JSON after retries",
        "raw_response": raw_response,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Flask application
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)


@app.route("/health", methods=["GET"])
def health():
    """Return server status and active model name."""
    if GEMINI_API_KEY == "YOUR_API_KEY_HERE":
        return jsonify({"status": "error", "message": "API key not set"}), 503
    return jsonify({"status": "ok", "model": GEMINI_MODEL})


@app.route("/parse", methods=["POST"])
def parse():
    """Decode incoming image, call Gemini, and return enriched task list."""
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "tasks": [], "error": "No JSON body"}), 400

    img_b64 = data.get("image")
    command = data.get("command", "")

    if not img_b64:
        return jsonify({"success": False, "tasks": [], "error": "Missing 'image' field"}), 400
    if not command:
        return jsonify({"success": False, "tasks": [], "error": "Missing 'command' field"}), 400

    try:
        img_bytes = base64.b64decode(img_b64)
        bgr_buf = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(bgr_buf, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_img)
    except Exception as e:
        return jsonify({"success": False, "tasks": [], "error": f"Image decode failed: {e}"}), 400

    result = call_gemini(pil_image, command)

    status_code = 200 if result["success"] else (207 if result["tasks"] else 400)
    return jsonify(result), status_code


@app.route("/inspect", methods=["POST"])
def inspect():
    """Inspect a single cropped cylinder for surface defects.

    Stage-2 endpoint for two-stage Task 2 inspection. Expects a JSON body
    with a single ``image`` field (base64-encoded JPEG/PNG of one cropped,
    upscaled cylinder). Returns ``condition``, ``defect_type``, and
    per-defect ``checks`` from the INSPECTION_PROMPT.
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"success": False, "error": "No JSON body"}), 400

    img_b64 = data.get("image")
    if not img_b64:
        return jsonify({"success": False, "error": "Missing 'image' field"}), 400

    try:
        img_bytes = base64.b64decode(img_b64)
        bgr_buf = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(bgr_buf, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_img)
    except Exception as e:
        return jsonify({"success": False, "error": f"Image decode failed: {e}"}), 400

    log.info(f"Inspect | Image: {pil_image.size}")
    result = call_gemini_inspect(pil_image)
    log.info(
        f"Inspect result: success={result['success']}, "
        f"condition={result.get('condition')}, defect={result.get('defect_type')}"
    )

    status_code = 200 if result["success"] else 400
    return jsonify(result), status_code


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gemini VLM server")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()

    if GEMINI_API_KEY == "YOUR_API_KEY_HERE":
        log.warning("GEMINI_API_KEY not set — set it in the file or export GEMINI_API_KEY=")
    else:
        log.info("Gemini API key configured")

    log.info(f"Starting Gemini VLM server on {args.host}:{args.port}")
    log.info(f"Model: {GEMINI_MODEL}")
    log.info("Local server (Qwen): http://127.0.0.1:5000")
    log.info(f"Gemini server:       http://127.0.0.1:{args.port}")

    app.run(host=args.host, port=args.port, debug=False)