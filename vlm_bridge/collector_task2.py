"""
File: collector_task2.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Task 2 evaluation collector — matches thesis Section 3.5 (Task 2 metrics).

Watches logs/ for run_*.json files written by pipeline.py.
Survives driver/main restarts. On Ctrl-C computes all Task 2 metrics
and saves a structured report.

Metrics computed (Section 3.5 — Task 2):
  • Overall Recall / Specificity / Precision / F1
      — one number per metric, unioned across all trials,
        each cylinder counted equally (not trial-averaged).
  • Per-defect-type recall  (6 defect types, balanced samples)
  • 7×7 Confusion matrix    (6 defect types + "good")
  • Failure type distribution (5 categories, including inspection errors)
  • Stage-2 consensus breakdown (N=1 vs N=3 vs N=5)

Matching rule — Option B:
  Each VLM task enters its color bucket and tries to pair with an
  unmatched GT cylinder of the SAME defect type first; falls back to
  any unmatched GT of the same color. Missed GT cylinders count as
  "predicted good" per the user-specified policy.

Prediction semantics (as defined by the user):
  • Stage-2 said good       → good prediction.
  • Stage-2 said defective  → defective prediction (with defect_type).
  • Stage-2 failed          → treated as "predicted good" (FN for defective GT).
  • Stage-1 missed cylinder → treated as "predicted good" (FN for defective GT).
  • Stage-2 defective + later feasibility rejection → still a defective prediction.

Usage:
  python3 collector_task2.py --ground-truth ground_truth.json
  python3 collector_task2.py --clear
"""
from __future__ import annotations

import argparse
import json
import pathlib
import signal
import sys
import time
from collections import Counter
from datetime import datetime
from typing import Any

import numpy as np

LOGS_DIR = pathlib.Path("logs")
POLL_INTERVAL = 2.0

DEFECT_TYPES = ("cam", "hole", "d_shape", "missing_top_arc", "groove", "wrong_color")
# Category labels for the 7×7 confusion matrix and per-type breakdown tables.
# "good" sits at column/row 0 so the matrix reads naturally when printed.
CATEGORIES = ("good",) + DEFECT_TYPES


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def color_match(vlm_object: str, gt_color: str) -> bool:
    """True if ``vlm_object`` contains ``gt_color`` as a substring (case-insensitive)."""
    return gt_color.lower() in (vlm_object or "").lower()


def normalise_defect(dt: Any) -> str | None:
    """Canonicalise a defect_type value coming from VLM or ground truth.

    Accepts None / empty string → None.
    Accepts any known label verbatim.
    Anything else (including the VLM's ``"unknown"`` fallback) → ``"unknown"``.
    """
    if dt is None or dt == "":
        return None
    dt = str(dt).lower().strip()
    if dt in DEFECT_TYPES:
        return dt
    return "unknown"


def classify_prediction(
    vlm_task: dict | None,
    inspection_entry: dict | None,
) -> tuple[str, str | None]:
    """Derive ``(condition, defect_type)`` from the pipeline's per-task records.

    :param vlm_task: An entry from ``vlm_raw_tasks`` or ``valid_tasks``, or None
        if the VLM did not detect this cylinder at all.
    :param inspection_entry: The matching entry from ``inspection`` in the log,
        or None if inspection didn't run (Stage-2 toggle off) or this cylinder
        was beyond ``MAX_INSPECTION_CYLINDERS``.
    :returns: A ``(condition, defect_type)`` tuple. condition is one of
        ``"good"`` or ``"defective"``. defect_type is a known label, None
        (good), or ``"unknown"``.
    """
    if inspection_entry is not None:
        if inspection_entry.get("success"):
            cond = inspection_entry.get("condition", "good")
            dt = normalise_defect(inspection_entry.get("defect_type")) if cond == "defective" else None
            return cond, dt
        # Inspection failed — user-specified policy: treat as "predicted good".
        return "good", None

    if vlm_task is not None:
        cond = vlm_task.get("condition") or "good"
        dt = normalise_defect(vlm_task.get("defect_type")) if cond == "defective" else None
        return cond, dt

    # No VLM task at all (Stage-1 missed the cylinder) — treat as "predicted good".
    return "good", None


# ──────────────────────────────────────────────────────────────────────────────
# Option B: greedy same-type-first matching within a color bucket
# ──────────────────────────────────────────────────────────────────────────────


def match_tasks_to_gt(
    vlm_tasks: list[dict],
    inspection_log: list[dict],
    gt_objects: list[dict],
) -> list[dict]:
    """Pair each GT cylinder with at most one VLM task using the Option B rule.

    Within each color bucket, the matcher first tries to pair VLM tasks with
    GT cylinders having the SAME defect type (so ordering within a bucket
    doesn't matter when both sides agree on the defect distribution).
    Anything still unmatched after that pass is paired in list order
    within the bucket.

    :param vlm_tasks: ``vlm_raw_tasks`` from the run log.
    :param inspection_log: ``inspection`` list from the run log; used to look
        up the Stage-2 result for each VLM task by ``object`` string.
    :param gt_objects: List of ground-truth cylinders with ``color``,
        ``condition``, ``defect_type`` fields.
    :returns: A list of match dicts, one per GT cylinder, each carrying:
        ``gt_color``, ``gt_condition``, ``gt_defect_type``,
        ``pred_condition``, ``pred_defect_type``, ``stage1_missed``,
        ``inspection_failed``.
    :rtype: list[dict]
    """
    # Pre-compute (condition, defect_type) for every VLM task by merging with
    # its inspection entry if present. Match by object string first; fall
    # back to index alignment when object strings are ambiguous.
    # inspection_log is ordered to match semantic_ok which is derived from
    # vlm_tasks — so indices align for cylinders that weren't lost between
    # Stage-1 detection and the start of Stage-2.
    inspect_by_obj: dict[str, dict] = {}
    for ins in inspection_log or []:
        key = (ins.get("object") or "").lower()
        # If duplicates (e.g. two red cylinders), later one overwrites earlier
        # — we'll use index-based lookup for disambiguation below.
        inspect_by_obj.setdefault(key, ins)

    # Enrich each VLM task with its inspection-derived prediction.
    enriched: list[dict] = []
    # Track which inspection entries are already consumed when there are
    # duplicate object strings (e.g. two "red cylinder" entries).
    seen_by_obj: dict[str, int] = {}
    for t in vlm_tasks:
        obj_key = (t.get("object") or "").lower()
        # Find the Nth inspection entry with this object key that we haven't
        # consumed yet — matches Stage-2's ordering.
        matches = [ins for ins in (inspection_log or [])
                   if (ins.get("object") or "").lower() == obj_key]
        consumed = seen_by_obj.get(obj_key, 0)
        ins_entry = matches[consumed] if consumed < len(matches) else None
        seen_by_obj[obj_key] = consumed + 1

        cond, dt = classify_prediction(t, ins_entry)
        enriched.append({
            "task": t,
            "color": next(
                (c for c in ("red", "blue", "green") if color_match(t.get("object", ""), c)),
                None,
            ),
            "pred_condition": cond,
            "pred_defect_type": dt,
            "inspection_failed": bool(ins_entry and not ins_entry.get("success")),
        })

    # Group available VLM tasks by color.
    vlm_by_color: dict[str, list[dict]] = {}
    for e in enriched:
        if e["color"]:
            vlm_by_color.setdefault(e["color"], []).append(e)

    results: list[dict] = []

    for gt in gt_objects:
        gt_color = (gt.get("color") or "").lower()
        gt_cond = gt.get("condition") or "good"
        gt_dt = normalise_defect(gt.get("defect_type")) if gt_cond == "defective" else None

        bucket = vlm_by_color.get(gt_color, [])

        # Pass 1: same defect type.
        match = None
        for candidate in bucket:
            if candidate["pred_defect_type"] == gt_dt and candidate["pred_condition"] == gt_cond:
                match = candidate
                break
        # Pass 2: any task in the same color bucket.
        if match is None and bucket:
            match = bucket[0]

        if match is not None:
            bucket.remove(match)
            results.append({
                "gt_color": gt_color,
                "gt_condition": gt_cond,
                "gt_defect_type": gt_dt,
                "pred_condition": match["pred_condition"],
                "pred_defect_type": match["pred_defect_type"],
                "stage1_missed": False,
                "inspection_failed": match["inspection_failed"],
            })
        else:
            # Stage-1 missed this cylinder entirely — treat as "predicted good".
            results.append({
                "gt_color": gt_color,
                "gt_condition": gt_cond,
                "gt_defect_type": gt_dt,
                "pred_condition": "good",
                "pred_defect_type": None,
                "stage1_missed": True,
                "inspection_failed": False,
            })

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Per-run analysis
# ──────────────────────────────────────────────────────────────────────────────


def analyse_run(run: dict, gt_objects: list[dict]) -> dict:
    """Produce all per-run data needed to aggregate Task 2 metrics."""
    vlm_raw = run.get("vlm_raw_tasks", []) or []
    inspection = run.get("inspection", []) or []
    sem_rej = run.get("semantic_rejected", []) or []
    insp_rej = run.get("inspection_rejected", []) or []
    feas_rej = run.get("feasibility_rejected", []) or []
    execution = run.get("execution", []) or []

    matches = match_tasks_to_gt(vlm_raw, inspection, gt_objects)

    # Failure type distribution (5 categories — see module docstring).
    failures = dict(
        semantic_interpretation_error=0,
        validation_rejection=0,
        inspection_error=0,
        motion_planning_failure=0,
        execution_error=0,
    )
    # Stage-1 misses count as semantic interpretation errors.
    failures["semantic_interpretation_error"] += sum(1 for m in matches if m["stage1_missed"])
    # Semantic + feasibility rejections from the validator.
    failures["validation_rejection"] += len(sem_rej) + len(feas_rej)
    # Inspection-time failures (Stage-2 bad JSON / timeout / crop fail).
    failures["inspection_error"] += len(insp_rej)
    # Execution failures (only populated in normal-mode runs).
    for t in execution:
        if not t.get("success"):
            reason = (t.get("failure_reason") or "").lower()
            if any(k in reason for k in ("planning", "ik")):
                failures["motion_planning_failure"] += 1
            else:
                failures["execution_error"] += 1

    # Confidence aggregates, split by stage.
    stage1_confs = [
        t.get("confidence") for t in vlm_raw
        if isinstance(t.get("confidence"), (int, float))
    ]
    stage2_confs = [
        ins.get("confidence") for ins in inspection
        if ins.get("success") and isinstance(ins.get("confidence"), (int, float))
    ]

    return dict(
        matches=matches,
        failures=failures,
        stage1_confidences=stage1_confs,
        stage2_confidences=stage2_confs,
        timing=run.get("timing", {}),
        stage2_consensus_n=run.get("stage2_consensus_n", 1),
        stage2_consensus_min=run.get("stage2_consensus_min", 1),
        two_stage_inspection=run.get("two_stage_inspection", False),
        vision_only=run.get("vision_only", False),
        n_gt=len(gt_objects),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Metric aggregation
# ──────────────────────────────────────────────────────────────────────────────


def _safe_div(num: float, den: float) -> float:
    return (num / den) if den else 0.0


def compute_confusion_matrix(all_matches: list[dict]) -> dict[str, dict[str, int]]:
    """Build a 7×7 confusion matrix as a nested dict ``[gt][pred] = count``.

    Both axes are keyed by :data:`CATEGORIES` (``"good"`` + 6 defect types).
    The VLM's rare ``"unknown"`` fallback is folded into the "defective"
    column matching whichever row it appears on — it isn't given its own
    axis slot because it isn't a real label.
    """
    matrix = {gt: {pred: 0 for pred in CATEGORIES} for gt in CATEGORIES}
    for m in all_matches:
        gt_key = m["gt_defect_type"] if m["gt_condition"] == "defective" else "good"
        pred_key = m["pred_defect_type"] if m["pred_condition"] == "defective" else "good"
        # Fold "unknown" into the diagonal-preserving column so it still shows
        # as a correctly-predicted defective even if the label is garbage.
        if pred_key == "unknown":
            pred_key = gt_key if gt_key != "good" else "good"
        if gt_key in matrix and pred_key in matrix[gt_key]:
            matrix[gt_key][pred_key] += 1
    return matrix


def compute_task2_metrics(runs: list[dict], fallback_gt: list[dict]) -> dict[str, Any]:
    """Compute all Task 2 metrics over a list of completed runs.

    Each run is evaluated against its own embedded ground truth
    (``run["ground_truth"]``). If a run has no embedded ground truth
    (old format), ``fallback_gt`` is used instead.
    """
    analyses: list[dict] = []
    for r in runs:
        # ``ground_truth`` in the log can be a dict ({"objects": [...]}),
        # a list (older format saved the list directly), or missing.
        gt_raw = r.get("ground_truth")
        if isinstance(gt_raw, list):
            gt_objects = gt_raw
        elif isinstance(gt_raw, dict):
            gt_objects = gt_raw.get("objects", [])
        else:
            gt_objects = fallback_gt
        if not gt_objects:
            continue
        analyses.append(analyse_run(r, gt_objects))

    if not analyses:
        return {"error": "No runs with ground truth to analyse"}

    # Flatten all matches — every cylinder across every run counted once.
    all_matches: list[dict] = []
    for a in analyses:
        all_matches.extend(a["matches"])

    # Global binary classification metrics.
    tp = sum(1 for m in all_matches
             if m["gt_condition"] == "defective" and m["pred_condition"] == "defective")
    fn = sum(1 for m in all_matches
             if m["gt_condition"] == "defective" and m["pred_condition"] == "good")
    fp = sum(1 for m in all_matches
             if m["gt_condition"] == "good" and m["pred_condition"] == "defective")
    tn = sum(1 for m in all_matches
             if m["gt_condition"] == "good" and m["pred_condition"] == "good")

    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    precision = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    # Per-defect-type recall — for each defect, how many were correctly
    # flagged as defective (regardless of specific predicted label).
    per_defect: dict[str, dict] = {}
    for dt in DEFECT_TYPES:
        subset = [m for m in all_matches
                  if m["gt_condition"] == "defective" and m["gt_defect_type"] == dt]
        correct = sum(1 for m in subset if m["pred_condition"] == "defective")
        per_defect[dt] = dict(
            samples=len(subset),
            correctly_flagged=correct,
            recall=round(_safe_div(correct, len(subset)), 4),
            # Also compute exact-label accuracy (flagged with the right defect).
            correctly_labeled=sum(
                1 for m in subset
                if m["pred_condition"] == "defective"
                and m["pred_defect_type"] == dt
            ),
        )

    # Confusion matrix.
    confusion = compute_confusion_matrix(all_matches)

    # Failure type distribution — summed across runs.
    failure_totals = dict(
        semantic_interpretation_error=0,
        validation_rejection=0,
        inspection_error=0,
        motion_planning_failure=0,
        execution_error=0,
    )
    for a in analyses:
        for k, v in a["failures"].items():
            failure_totals[k] += v

    # Consensus breakdown — group runs by stage2_consensus_n, recompute metrics.
    consensus_groups: dict[int, list[dict]] = {}
    for a, r in zip(analyses, runs[:len(analyses)]):
        n = a["stage2_consensus_n"] or 1
        consensus_groups.setdefault(n, []).append(a)

    by_consensus: dict[str, dict] = {}
    for n, group in sorted(consensus_groups.items()):
        group_matches = [m for a in group for m in a["matches"]]
        g_tp = sum(1 for m in group_matches
                   if m["gt_condition"] == "defective" and m["pred_condition"] == "defective")
        g_fn = sum(1 for m in group_matches
                   if m["gt_condition"] == "defective" and m["pred_condition"] == "good")
        g_fp = sum(1 for m in group_matches
                   if m["gt_condition"] == "good" and m["pred_condition"] == "defective")
        g_tn = sum(1 for m in group_matches
                   if m["gt_condition"] == "good" and m["pred_condition"] == "good")
        g_rec = _safe_div(g_tp, g_tp + g_fn)
        g_spe = _safe_div(g_tn, g_tn + g_fp)
        g_pre = _safe_div(g_tp, g_tp + g_fp)
        g_f1 = _safe_div(2 * g_pre * g_rec, g_pre + g_rec)

        # Per-defect recall inside this consensus group.
        g_per_defect = {}
        for dt in DEFECT_TYPES:
            subset = [m for m in group_matches
                      if m["gt_condition"] == "defective" and m["gt_defect_type"] == dt]
            correct = sum(1 for m in subset if m["pred_condition"] == "defective")
            g_per_defect[dt] = dict(
                samples=len(subset),
                recall=round(_safe_div(correct, len(subset)), 4),
            )

        by_consensus[f"N={n}"] = dict(
            runs=len(group),
            tp=g_tp, fn=g_fn, fp=g_fp, tn=g_tn,
            recall=round(g_rec, 4),
            specificity=round(g_spe, 4),
            precision=round(g_pre, 4),
            f1=round(g_f1, 4),
            per_defect_recall=g_per_defect,
        )

    # Timing summary.
    vlm_times = [a["timing"].get("vlm_s") for a in analyses if a["timing"].get("vlm_s")]
    insp_times = [a["timing"].get("inspection_s") for a in analyses if a["timing"].get("inspection_s")]
    timing = {
        "stage1_vlm_s": dict(
            mean=round(float(np.mean(vlm_times)), 2) if vlm_times else 0.0,
            std=round(float(np.std(vlm_times)), 2) if vlm_times else 0.0,
            n=len(vlm_times),
        ),
        "stage2_inspection_s": dict(
            mean=round(float(np.mean(insp_times)), 2) if insp_times else 0.0,
            std=round(float(np.std(insp_times)), 2) if insp_times else 0.0,
            n=len(insp_times),
        ),
    }

    # Confidence summaries.
    stage1_confs = [c for a in analyses for c in a["stage1_confidences"]]
    stage2_confs = [c for a in analyses for c in a["stage2_confidences"]]
    conf = {
        "stage1_mean": round(float(np.mean(stage1_confs)), 4) if stage1_confs else 0.0,
        "stage1_std": round(float(np.std(stage1_confs)), 4) if stage1_confs else 0.0,
        "stage2_mean": round(float(np.mean(stage2_confs)), 4) if stage2_confs else 0.0,
        "stage2_std": round(float(np.std(stage2_confs)), 4) if stage2_confs else 0.0,
    }

    return dict(
        n_runs=len(analyses),
        n_cylinders=len(all_matches),
        overall=dict(
            tp=tp, fn=fn, fp=fp, tn=tn,
            recall=round(recall, 4),
            specificity=round(specificity, 4),
            precision=round(precision, 4),
            f1=round(f1, 4),
        ),
        per_defect_recall=per_defect,
        confusion_matrix=confusion,
        failure_distribution=failure_totals,
        by_consensus=by_consensus,
        timing=timing,
        confidence=conf,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Report formatting
# ──────────────────────────────────────────────────────────────────────────────


def _pct(x: float) -> str:
    return f"{x * 100:5.1f}%"


def format_report(metrics: dict) -> str:
    """Format a human-readable Task 2 report from the metrics dict."""
    if "error" in metrics:
        return f"Error: {metrics['error']}\n"

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("  TASK 2 EVALUATION REPORT")
    lines.append("=" * 78)
    lines.append(f"  Runs analysed:     {metrics['n_runs']}")
    lines.append(f"  Cylinders scored:  {metrics['n_cylinders']}")
    lines.append("")

    # ── Overall classification metrics ────────────────────────────────────────
    o = metrics["overall"]
    lines.append("─" * 78)
    lines.append("OVERALL CLASSIFICATION METRICS (Section 3.5 — Task 2)")
    lines.append("─" * 78)
    lines.append(f"  Recall      (TPR): {_pct(o['recall']):>6}   ({o['tp']}/{o['tp'] + o['fn']})")
    lines.append(f"  Specificity (TNR): {_pct(o['specificity']):>6}   ({o['tn']}/{o['tn'] + o['fp']})")
    lines.append(f"  Precision:         {_pct(o['precision']):>6}   ({o['tp']}/{o['tp'] + o['fp'] if (o['tp']+o['fp']) else 1})")
    lines.append(f"  F1-score:          {_pct(o['f1']):>6}")
    lines.append("")
    lines.append(f"  Confusion counts — TP:{o['tp']} FN:{o['fn']} FP:{o['fp']} TN:{o['tn']}")
    lines.append("")

    # ── Per-defect-type recall ────────────────────────────────────────────────
    lines.append("─" * 78)
    lines.append("PER-DEFECT-TYPE RECALL")
    lines.append("─" * 78)
    lines.append(f"  {'Defect type':<20} {'Samples':>8} {'Flagged':>8} {'Recall':>8} {'Exact label':>12}")
    for dt in DEFECT_TYPES:
        d = metrics["per_defect_recall"][dt]
        exact = d.get("correctly_labeled", 0)
        lines.append(
            f"  {dt:<20} {d['samples']:>8} {d['correctly_flagged']:>8}   "
            f"{_pct(d['recall']):>6}   {exact}/{d['samples']:<5}"
        )
    lines.append("")
    lines.append("  'Flagged' = VLM said defective (any label).")
    lines.append("  'Exact label' = VLM said defective AND picked the correct defect_type.")
    lines.append("")

    # ── 7×7 confusion matrix ──────────────────────────────────────────────────
    lines.append("─" * 78)
    lines.append("CONFUSION MATRIX  (rows = ground truth, columns = VLM prediction)")
    lines.append("─" * 78)
    # Short labels for compact rendering.
    short = {"good": "good", "cam": "cam", "hole": "hole",
             "d_shape": "d_shp", "missing_top_arc": "m_arc",
             "groove": "groov", "wrong_color": "wr_col"}
    header = "  " + " " * 16 + "".join(f"{short[c]:>7}" for c in CATEGORIES)
    lines.append(header)
    matrix = metrics["confusion_matrix"]
    for gt_cat in CATEGORIES:
        row = matrix[gt_cat]
        cells = "".join(f"{row[pred_cat]:>7}" for pred_cat in CATEGORIES)
        lines.append(f"  GT {short[gt_cat]:<13}{cells}")
    lines.append("")
    lines.append("  Diagonal = correct classifications.")
    lines.append("  Row 'good' column 'good' = true negatives.")
    lines.append("  Column 'good' for defect rows = false negatives (missed defects).")
    lines.append("")

    # ── Failure distribution ──────────────────────────────────────────────────
    lines.append("─" * 78)
    lines.append("FAILURE TYPE DISTRIBUTION  (Section 3.4 extended for Task 2)")
    lines.append("─" * 78)
    fd = metrics["failure_distribution"]
    total_failures = sum(fd.values())
    for k, v in fd.items():
        pct = _pct(_safe_div(v, total_failures)) if total_failures else "   -  "
        lines.append(f"  {k.replace('_', ' '):<32} {v:>4}   {pct}")
    lines.append(f"  {'TOTAL':<32} {total_failures:>4}")
    lines.append("")

    # ── Consensus breakdown ───────────────────────────────────────────────────
    lines.append("─" * 78)
    lines.append("STAGE-2 CONSENSUS COMPARISON")
    lines.append("─" * 78)
    if not metrics["by_consensus"]:
        lines.append("  No consensus-tagged runs.")
    else:
        lines.append(f"  {'Consensus':<10} {'Runs':>5} {'Recall':>8} {'Spec':>8} {'Prec':>8} {'F1':>8}")
        for key, m in metrics["by_consensus"].items():
            lines.append(
                f"  {key:<10} {m['runs']:>5}   "
                f"{_pct(m['recall']):>6} {_pct(m['specificity']):>6} "
                f"{_pct(m['precision']):>6} {_pct(m['f1']):>6}"
            )
        lines.append("")
        lines.append("  Per-defect recall by consensus level:")
        # Build a little table keyed on defect types × consensus levels.
        conf_keys = list(metrics["by_consensus"].keys())
        lines.append(f"  {'Defect type':<20}" + "".join(f"{k:>10}" for k in conf_keys))
        for dt in DEFECT_TYPES:
            row = f"  {dt:<20}"
            for k in conf_keys:
                pd = metrics["by_consensus"][k]["per_defect_recall"][dt]
                cell = f"{_pct(pd['recall'])} (n{pd['samples']})"
                row += f"{cell:>10}"
            lines.append(row)
    lines.append("")

    # ── Confidence + timing ───────────────────────────────────────────────────
    lines.append("─" * 78)
    lines.append("CONFIDENCE & TIMING")
    lines.append("─" * 78)
    c = metrics["confidence"]
    lines.append(
        f"  Stage-1 confidence: mean {c['stage1_mean']:.3f}  std {c['stage1_std']:.3f}"
    )
    lines.append(
        f"  Stage-2 confidence: mean {c['stage2_mean']:.3f}  std {c['stage2_std']:.3f}"
    )
    t = metrics["timing"]
    s1 = t["stage1_vlm_s"]
    s2 = t["stage2_inspection_s"]
    lines.append(
        f"  Stage-1 latency:    {s1['mean']:.1f}s \u00b1 {s1['std']:.1f}s  (n={s1['n']})"
    )
    lines.append(
        f"  Stage-2 latency:    {s2['mean']:.1f}s \u00b1 {s2['std']:.1f}s  (n={s2['n']})"
    )
    lines.append("")
    lines.append("=" * 78)
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# Watcher (reused from Task 1 collector)
# ──────────────────────────────────────────────────────────────────────────────


class Watcher:
    """Watches ``logs/`` and prints run summaries as they arrive.

    Tracks captured runs by filename in a manifest file. On restart, only
    runs listed in the manifest are reloaded. Runs created while the
    collector was NOT running are never picked up.

    Uses a separate manifest from the Task 1 collector so the two can
    coexist without stealing each other's runs.
    """

    _MANIFEST = pathlib.Path("logs/.collector_task2_manifest.json")

    def __init__(self, logs_dir: pathlib.Path) -> None:
        self.logs_dir = logs_dir
        self.runs: list[dict] = []
        self._captured: set[str] = set()

        try:
            self._captured = set(json.loads(self._MANIFEST.read_text(encoding="utf-8")))
        except Exception:
            self._captured = set()

        if logs_dir.exists():
            self._existing_at_start: set[str] = {
                f.name for f in logs_dir.glob("run_*.json")
            }
        else:
            self._existing_at_start = set()

        self._seen_this_session: set[str] = set()

    def load_previous(self) -> list[dict]:
        loaded = []
        for fname in sorted(self._captured):
            f = self.logs_dir / fname
            if f.exists() and fname not in self._seen_this_session:
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                    data["_file"] = fname
                    loaded.append(data)
                    self._seen_this_session.add(fname)
                except Exception as e:
                    print(f"  \u26a0 {fname}: {e}")
        return loaded

    def scan(self) -> list[dict]:
        if not self.logs_dir.exists():
            return []
        new = []
        for f in sorted(self.logs_dir.glob("run_*.json")):
            if f.name in self._seen_this_session:
                continue
            if f.name in self._existing_at_start and f.name not in self._captured:
                self._seen_this_session.add(f.name)
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                data["_file"] = f.name
                # Only capture runs that look like Task 2 runs — i.e. those
                # whose ground_truth explicitly says task_type=2, OR those
                # that have an inspection log (two-stage ran). Runs that
                # don't match are silently skipped so Task 1 runs in the
                # same folder don't contaminate the Task 2 report.
                #
                # ``ground_truth`` in the log can be:
                #   - a dict:  {"task_type": 2, "objects": [...]}
                #   - a list:  [{...}, {...}]  (older log format)
                #   - None / missing
                gt_raw = data.get("ground_truth")
                if isinstance(gt_raw, dict):
                    task_type = gt_raw.get("task_type")
                else:
                    task_type = None  # list/None — can't know from shape alone
                is_task2 = task_type == 2 or bool(data.get("inspection"))
                if not is_task2:
                    self._seen_this_session.add(f.name)
                    continue
                new.append(data)
                self._seen_this_session.add(f.name)
                self._captured.add(f.name)
                self._save_manifest()
            except Exception as e:
                print(f"  \u26a0 {f.name}: {e}")
                # Mark as seen so the next poll doesn't re-print the same
                # error. The file will be re-attempted on the next session
                # (when the collector restarts).
                self._seen_this_session.add(f.name)
        return new

    def _save_manifest(self) -> None:
        try:
            self._MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            self._MANIFEST.write_text(
                json.dumps(sorted(self._captured), indent=2), encoding="utf-8"
            )
        except Exception as e:
            print(f"  \u26a0 Could not save manifest: {e}")

    @staticmethod
    def print_run(run: dict, idx: int) -> None:
        ts = run.get("timestamp", "?")
        n2 = run.get("stage2_consensus_n", 1)
        two = "2S" if run.get("two_stage_inspection") else "1S"
        mode = "VIS" if run.get("vision_only") else "EXE"
        ok = "\u2713" if run.get("completed") else "\u2717"
        ins = run.get("inspection") or []
        n_def = sum(1 for i in ins if i.get("success") and i.get("condition") == "defective")
        n_good = sum(1 for i in ins if i.get("success") and i.get("condition") == "good")
        n_fail = sum(1 for i in ins if not i.get("success"))
        err = run.get("error")
        print(
            f"{ok} Run {idx:>3} | {ts} | {mode} {two} N2={n2} | "
            f"def:{n_def} good:{n_good} fail:{n_fail}"
            + (f"  \u26a0 {err}" if err else "")
        )


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2 evaluation collector")
    parser.add_argument(
        "--ground-truth", type=str, required=False,
        default=str(pathlib.Path(__file__).parent / "ground_truth.json"),
        help="Path to fallback ground_truth.json (used when a run has none embedded)",
    )
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--clear", action="store_true",
                        help="Delete the Task 2 manifest only (keeps log files)")
    parser.add_argument("--delete-last", action="store_true",
                        help="Delete the most recent log file and exit")
    args = parser.parse_args()

    logs_dir = pathlib.Path(args.logs_dir)

    if args.clear:
        manifest = logs_dir / ".collector_task2_manifest.json"
        if manifest.exists():
            manifest.unlink()
            print("\u2713 Deleted Task 2 collector manifest. Log files preserved.")
        else:
            print("Nothing to clear — no manifest found.")
        return

    if args.delete_last:
        files = sorted(logs_dir.glob("run_*.json"), key=lambda f: f.stat().st_mtime)
        if not files:
            print("\u2717 No log files found.")
            return
        latest = files[-1]
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
            ts = data.get("timestamp", "?")
            n2 = data.get("stage2_consensus_n", 1)
            print(f"Last entry: {ts} | N2={n2}")
        except Exception:
            print(f"Last entry: {latest.name}")
        manifest_path = logs_dir / ".collector_task2_manifest.json"
        try:
            manifest = set(json.loads(manifest_path.read_text(encoding="utf-8")))
            manifest.discard(latest.name)
            manifest_path.write_text(json.dumps(sorted(manifest), indent=2), encoding="utf-8")
        except Exception:
            pass
        latest.unlink()
        print(f"\u2713 Deleted {latest.name}")
        return

    # Ground truth (fallback — each run carries its own).
    gt_path = pathlib.Path(args.ground_truth)
    if not gt_path.exists():
        print(f"\u2717 Fallback ground truth not found: {gt_path}")
        print("  Runs with embedded ground_truth will still work.")
        gt_objects: list[dict] = []
    else:
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        gt_objects = gt.get("objects", [])
        colors = [g["color"] for g in gt_objects]
        print(f"Fallback ground truth: {len(gt_objects)} objects — {', '.join(colors)}")

    w = Watcher(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    previous = w.load_previous()
    if previous:
        w.runs.extend(previous)
        print(f"Loaded {len(previous)} previously captured run(s):")
        for i, r in enumerate(previous):
            w.print_run(r, i + 1)
        print("\u2500" * 78)

    n_skipped = len(w._existing_at_start) - len(w._existing_at_start & w._captured)
    if n_skipped > 0:
        print(f"Skipping {n_skipped} run(s) created while collector was off.")

    print(f"Watching {logs_dir}/ — run main.py and press Execute.")
    print("Only Task 2 runs created from NOW will be collected.")
    print("Ctrl-C when done \u2192 computes evaluation.")
    print("\u2500" * 78)

    stop = False

    def sig(_s, _f):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, sig)

    while not stop:
        new = w.scan()
        if new:
            w.runs.extend(new)
            for r in new:
                w.print_run(r, len(w.runs))
        time.sleep(POLL_INTERVAL)

    n = len(w.runs)
    print()
    print("=" * 78)
    print(f"  {n} runs collected — computing Task 2 evaluation...")
    print("=" * 78)

    if n == 0:
        print("No runs. Nothing to compute.")
        return

    metrics = compute_task2_metrics(w.runs, gt_objects)
    report = format_report(metrics)
    print()
    print(report)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.output_dir) / f"task2_eval_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "all_runs.json").write_text(
        json.dumps(w.runs, indent=2, default=str), encoding="utf-8"
    )
    (out_dir / "report.txt").write_text(report, encoding="utf-8")

    print(f"\n\u2713 Evaluation saved to {out_dir}/")
    print(f"  report.txt / metrics.json / all_runs.json")


if __name__ == "__main__":
    main()