"""
File: collector.py
Author: Raphael Schmidt
────────────────────────────────────────────────────────────────────────────────
Task 1 evaluation collector — matches thesis Sections 3.4 and 3.5.

Watches logs/ for run_*.json files written by pipeline.py.
Survives driver/main restarts. On Ctrl-C computes all Task 1 metrics
and saves a structured report.

Metrics computed (Section 3.5 — Task 1):
  • Task Success Rate (TSR): correctly placed / total GT objects
  • VLM Colour Classification Accuracy
  • Validation Gate Pass Rate
  • Failure Type Distribution (4 categories, Section 3.4)
  • TSR with validation ON vs OFF (direct comparison, Section 3.5)
  • Consensus comparison: N=1 vs N=3 vs N=5 (VLM accuracy + gate pass rate)
  • Per-scene-configuration breakdown

Scene configurations are tagged automatically from ground-truth + pipeline flags:
  • 3-color spread   (3 distinct colors, normal layout)
  • 2-color duplicate (2 distinct colors, one repeated)
  • 1-color triple    (all 3 cylinders same color)
  • clustered         (vision-only runs)

Usage:
  python3 collector.py --ground-truth ground_truth.json
  python3 collector.py --clear
"""
from __future__ import annotations

import argparse
import json
import pathlib
import signal
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np

LOGS_DIR      = pathlib.Path("logs")
POLL_INTERVAL = 2.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def color_match(vlm_object: str, gt_color: str) -> bool:
    return gt_color.lower() in vlm_object.lower()


def target_match(vlm_target: str, gt_target: str) -> bool:
    return gt_target.lower() in vlm_target.lower() or vlm_target.lower() in gt_target.lower()


def infer_scene_config(gt_objects: list[dict], run: dict) -> str:
    """Derive a scene-config label from ground-truth objects and run mode."""
    colors = [g["color"].lower() for g in gt_objects]
    unique = set(colors)
    mode   = "_vision" if run.get("vision_only") else ""
    if len(unique) == 1:
        return f"1color_triple{mode}"
    if len(unique) == 2:
        return f"2color_duplicate{mode}"
    return f"3color_spread{mode}"


# ── Per-run analysis ──────────────────────────────────────────────────────────

def analyse_run(run: dict, gt_objects: list[dict]) -> dict:
    """Analyse one pipeline run against ground truth.
    Returns all data needed for Sections 3.4 and 3.5 metrics."""
    n_gt        = len(gt_objects)
    raw_tasks   = run.get("vlm_raw_tasks", [])
    valid_tasks = run.get("valid_tasks", [])
    sem_rej     = run.get("semantic_rejected", [])
    feas_rej    = run.get("feasibility_rejected", [])
    execution   = run.get("execution", [])
    is_vision   = run.get("vision_only", False)
    n_consensus = run.get("n_consensus_runs", 1)

    # 1. VLM colour + target accuracy
    vlm_color_correct = 0
    vlm_target_correct = 0
    matched_gt: set[int] = set()
    for task in raw_tasks:
        obj = task.get("object", "")
        for gi, g in enumerate(gt_objects):
            if gi not in matched_gt and color_match(obj, g["color"]):
                vlm_color_correct += 1
                matched_gt.add(gi)
                if target_match(task.get("target", ""), g.get("target", "")):
                    vlm_target_correct += 1
                break
    vlm_missed = n_gt - len(matched_gt)

    confidences = [t.get("confidence", 0) for t in raw_tasks
                   if isinstance(t.get("confidence"), (int, float))]

    # 2. Validation gate
    n_val_passed  = run.get("feasibility_ok", 0)
    n_val_rejected = len(sem_rej) + len(feas_rej)
    n_vlm_total    = len(raw_tasks)
    pass_rate      = n_val_passed / n_vlm_total if n_vlm_total > 0 else 0

    # 3. Failure type distribution (Section 3.4)
    failures = dict(semantic_interpretation_error=0, validation_rejection=0,
                    motion_planning_failure=0, execution_error=0)
    failures["semantic_interpretation_error"] += vlm_missed
    failures["semantic_interpretation_error"] += len(raw_tasks) - vlm_color_correct
    failures["validation_rejection"]          += n_val_rejected
    for t in execution:
        if not t.get("success"):
            reason = (t.get("failure_reason") or "").lower()
            if any(k in reason for k in ("planning", "ik")):
                failures["motion_planning_failure"] += 1
            else:
                failures["execution_error"] += 1

    # 4. TSR (execution runs only)
    correctly_placed = 0
    for t in execution:
        if t.get("success"):
            obj    = t.get("object", "")
            target = t.get("target", "")
            for g in gt_objects:
                if color_match(obj, g["color"]) and target_match(target, g.get("target", "")):
                    correctly_placed += 1
                    break
    tsr_with_val    = correctly_placed / n_gt if n_gt > 0 else 0
    tsr_without_val = vlm_target_correct / n_gt if n_gt > 0 else 0

    # 5. Rejected-task quality
    rejected_correct = rejected_wrong = 0
    for r in (sem_rej + feas_rej):
        obj = r.get("object", "")
        if any(color_match(obj, g["color"]) for g in gt_objects):
            rejected_correct += 1
        else:
            rejected_wrong += 1

    return dict(
        n_gt=n_gt, is_vision_only=is_vision, n_consensus=n_consensus,
        scene_config=infer_scene_config(gt_objects, run),
        vlm_detections=n_vlm_total, vlm_color_correct=vlm_color_correct,
        vlm_target_correct=vlm_target_correct, vlm_missed=vlm_missed,
        confidences=confidences,
        val_passed=n_val_passed, val_rejected=n_val_rejected, val_pass_rate=pass_rate,
        failures=failures,
        correctly_placed=correctly_placed,
        tsr_with_validation=tsr_with_val, tsr_without_validation=tsr_without_val,
        rejected_correct=rejected_correct, rejected_wrong=rejected_wrong,
    )


# ── Metric helpers ────────────────────────────────────────────────────────────

def _mean_std(values: list[float]) -> dict:
    if not values:
        return dict(mean=0.0, std=0.0, n=0)
    return dict(mean=round(float(np.mean(values)), 4),
                std=round(float(np.std(values)), 4),
                n=len(values))


def _tsr_block(analyses: list[dict], n_gt: int) -> dict:
    tsrs = [a["correctly_placed"] / n_gt for a in analyses] if n_gt > 0 else []
    b    = _mean_std(tsrs)
    b["TSR_percent"]          = f"{b['mean']*100:.1f}%"
    b["correctly_placed_total"] = sum(a["correctly_placed"] for a in analyses)
    b["total_objects"]          = n_gt * len(analyses)
    b["per_run_TSR"]            = [round(t, 4) for t in tsrs]
    return b


def _vlm_accuracy_block(analyses: list[dict]) -> dict:
    n_gt = analyses[0]["n_gt"] if analyses else 1
    color_accs  = [a["vlm_color_correct"]  / n_gt for a in analyses]
    target_accs = [a["vlm_target_correct"] / n_gt for a in analyses]
    confs       = [c for a in analyses for c in a["confidences"]]
    return dict(
        colour_accuracy=_mean_std(color_accs),
        target_accuracy=_mean_std(target_accs),
        confidence=dict(mean=round(float(np.mean(confs)), 4) if confs else 0,
                        std=round(float(np.std(confs)),  4) if confs else 0),
    )


def _gate_block(analyses: list[dict]) -> dict:
    pass_rates = [a["val_pass_rate"] for a in analyses]
    return dict(
        **_mean_std(pass_rates),
        total_passed=sum(a["val_passed"]   for a in analyses),
        total_rejected=sum(a["val_rejected"] for a in analyses),
    )


# ── Main metrics computation ──────────────────────────────────────────────────

def compute_task1_metrics(runs: list[dict], fallback_gt: list[dict]) -> dict[str, Any]:
    """Compute all Task 1 metrics.

    Each run is evaluated against its own embedded ground truth
    (``run["ground_truth"]``). If a run has no embedded ground truth
    (old format), ``fallback_gt`` is used instead.
    """
    analyses_with_runs = []
    for r in runs:
        gt = r.get("ground_truth") or fallback_gt
        analyses_with_runs.append((analyse_run(r, gt), r))

    n_gt   = len(fallback_gt)  # for display purposes
    n_runs = len(runs)

    all_analyses = [a for a, _ in analyses_with_runs]

    # Split by mode / validation
    vision_runs  = [(a, r) for a, r in analyses_with_runs if a["is_vision_only"]]
    exec_val_on  = [(a, r) for a, r in analyses_with_runs
                   if not a["is_vision_only"] and not r.get("skip_validation", False)]
    exec_val_off = [(a, r) for a, r in analyses_with_runs
                   if not a["is_vision_only"] and     r.get("skip_validation", False)]

    val_on_analyses  = [a for a, _ in exec_val_on]
    val_off_analyses = [a for a, _ in exec_val_off]
    vision_analyses  = [a for a, _ in vision_runs]

    metrics: dict[str, Any] = {}

    # ── Run summary ───────────────────────────────────────────────────────────
    metrics["run_summary"] = dict(
        total_runs=n_runs,
        execution_validation_ON=len(exec_val_on),
        execution_validation_OFF=len(exec_val_off),
        vision_only_runs=len(vision_runs),
        gt_objects_per_scene=n_gt,
    )

    # ── VLM output quality (all runs) ─────────────────────────────────────────
    metrics["vlm_colour_classification_accuracy"] = _mean_std(
        [a["vlm_color_correct"] / n_gt for a in all_analyses])
    metrics["vlm_target_assignment_accuracy"] = _mean_std(
        [a["vlm_target_correct"] / n_gt for a in all_analyses])
    det_counts = [a["vlm_detections"] for a in all_analyses]
    metrics["vlm_detection_count"] = dict(
        mean=round(float(np.mean(det_counts)), 2) if det_counts else 0,
        std=round(float(np.std(det_counts)),  2) if det_counts else 0,
        expected=n_gt,
        total_missed=sum(a["vlm_missed"] for a in all_analyses),
    )
    all_confs = [c for a in all_analyses for c in a["confidences"]]
    metrics["vlm_confidence"] = dict(
        mean=round(float(np.mean(all_confs)), 4) if all_confs else 0,
        std= round(float(np.std(all_confs)),  4) if all_confs else 0,
        min= round(float(np.min(all_confs)),  4) if all_confs else 0,
        max= round(float(np.max(all_confs)),  4) if all_confs else 0,
    )

    # ── Validation gate (val-ON + vision runs) ────────────────────────────────
    val_on_all = val_on_analyses if val_on_analyses else vision_analyses
    if val_on_all:
        metrics["validation_gate_pass_rate"] = _gate_block(val_on_all)

    # Rejection reason breakdown
    val_on_runs = [r for _, r in exec_val_on] + [r for _, r in vision_runs]
    reasons: list[str] = []
    for r in val_on_runs:
        for rej in r.get("semantic_rejected", []):
            reasons.append(rej.get("reason", "unknown"))
        for rej in r.get("feasibility_rejected", []):
            reasons.append(rej.get("reason", "unknown"))
    if reasons:
        grouped: dict[str, int] = {}
        for reason in reasons:
            key = reason.split(":")[0].strip() if ":" in reason else reason[:50]
            grouped[key] = grouped.get(key, 0) + 1
        metrics["validation_rejection_reasons"] = dict(
            sorted(grouped.items(), key=lambda x: -x[1]))

    # ── Failure type distribution ─────────────────────────────────────────────
    cats = ["semantic_interpretation_error", "validation_rejection",
            "motion_planning_failure", "execution_error"]
    metrics["failure_type_distribution"] = dict(
        totals={c: sum(a["failures"][c] for a in all_analyses) for c in cats},
        per_run_average={c: round(float(np.mean([a["failures"][c]
                          for a in all_analyses])), 2) for c in cats},
    )

    # ── TSR ───────────────────────────────────────────────────────────────────
    if val_on_analyses:
        metrics["TSR_validation_ON"]  = _tsr_block(val_on_analyses,  n_gt)
    if val_off_analyses:
        metrics["TSR_validation_OFF"] = _tsr_block(val_off_analyses, n_gt)
    if val_on_analyses and val_off_analyses:
        tsr_on  = float(np.mean([a["correctly_placed"] / n_gt for a in val_on_analyses]))
        tsr_off = float(np.mean([a["correctly_placed"] / n_gt for a in val_off_analyses]))
        metrics["validation_ON_vs_OFF"] = dict(
            TSR_validation_ON=f"{tsr_on*100:.1f}%",
            TSR_validation_OFF=f"{tsr_off*100:.1f}%",
            difference=f"{(tsr_on - tsr_off)*100:.1f}%",
            runs_with_validation=len(val_on_analyses),
            runs_without_validation=len(val_off_analyses),
        )
    elif val_on_analyses:
        metrics["validation_ON_vs_OFF"] = {"note": "No validation-OFF runs yet."}
    elif val_off_analyses:
        metrics["validation_ON_vs_OFF"] = {"note": "No validation-ON runs yet."}

    # ── Consensus comparison: N=1 vs N=3 vs N=5 ──────────────────────────────
    consensus_groups: dict[int, list[dict]] = {}
    for a in all_analyses:
        n = a["n_consensus"]
        consensus_groups.setdefault(n, []).append(a)

    consensus_report: dict[str, Any] = {}
    for n_c in sorted(consensus_groups):
        group = consensus_groups[n_c]
        exec_grp   = [a for a in group if not a["is_vision_only"]]
        vision_grp = [a for a in group if a["is_vision_only"]]
        entry: dict[str, Any] = dict(total_runs=len(group))
        entry["vlm_accuracy"] = _vlm_accuracy_block(group)
        val_grp = [a for a in group if a["val_pass_rate"] > 0 or not a["is_vision_only"]]
        if val_grp:
            entry["validation_gate"] = _gate_block(val_grp)
        if exec_grp:
            entry["TSR"] = _tsr_block(exec_grp, n_gt)
        entry["execution_runs"] = len(exec_grp)
        entry["vision_only_runs"] = len(vision_grp)
        consensus_report[f"consensus_N{n_c}"] = entry

    if len(consensus_groups) > 1:
        metrics["consensus_comparison"] = consensus_report
    elif consensus_groups:
        metrics["consensus_comparison"] = consensus_report
        metrics["consensus_comparison"]["note"] = (
            "Only one consensus level collected so far. "
            "Run with N=3 and N=5 (Vision Only) to enable comparison.")

    # ── Per-scene-configuration breakdown ────────────────────────────────────
    scene_configs = {}
    for a in all_analyses:
        cfg = a["scene_config"]
        scene_configs.setdefault(cfg, []).append(a)

    scene_report: dict[str, Any] = {}
    for cfg, group in scene_configs.items():
        exec_grp = [a for a in group if not a["is_vision_only"]]
        entry: dict[str, Any] = dict(
            total_runs=len(group),
            execution_runs=len(exec_grp),
            vision_only_runs=len(group) - len(exec_grp),
        )
        entry["vlm_accuracy"] = _vlm_accuracy_block(group)
        if exec_grp:
            val_on_grp  = [a for a in exec_grp if a["val_pass_rate"] >= 0]
            entry["TSR_validation_ON"] = _tsr_block(
                [a for a in exec_grp if not any(
                    r.get("skip_validation") for r in runs
                    if r.get("timestamp") in [])],  # approximation — split below
                n_gt)
        scene_report[cfg] = entry

    # Better scene split: match analyses back to runs for skip_validation flag
    scene_report2: dict[str, Any] = {}
    for cfg in set(a["scene_config"] for a in all_analyses):
        grp_pairs = [(a, r) for a, r in analyses_with_runs if a["scene_config"] == cfg]
        exec_on  = [a for a, r in grp_pairs
                    if not a["is_vision_only"] and not r.get("skip_validation", False)]
        exec_off = [a for a, r in grp_pairs
                    if not a["is_vision_only"] and     r.get("skip_validation", False)]
        vision   = [a for a, r in grp_pairs if a["is_vision_only"]]
        all_grp  = [a for a, _ in grp_pairs]
        entry: dict[str, Any] = dict(
            total_runs=len(grp_pairs),
            execution_val_ON=len(exec_on),
            execution_val_OFF=len(exec_off),
            vision_only=len(vision),
        )
        entry["vlm_accuracy"] = _vlm_accuracy_block(all_grp)
        if exec_on:
            entry["TSR_validation_ON"]  = _tsr_block(exec_on,  n_gt)
        if exec_off:
            entry["TSR_validation_OFF"] = _tsr_block(exec_off, n_gt)
        if exec_on and exec_off:
            tsr_on  = float(np.mean([a["correctly_placed"] / n_gt for a in exec_on]))
            tsr_off = float(np.mean([a["correctly_placed"] / n_gt for a in exec_off]))
            entry["TSR_ON_vs_OFF"] = dict(
                ON=f"{tsr_on*100:.1f}%", OFF=f"{tsr_off*100:.1f}%",
                difference=f"{(tsr_on - tsr_off)*100:.1f}%")
        val_grp = exec_on + vision
        if val_grp:
            entry["validation_gate"] = _gate_block(val_grp)
        scene_report2[cfg] = entry

    metrics["scene_configuration_breakdown"] = scene_report2

    # ── Timing ────────────────────────────────────────────────────────────────
    def timing_block(key: str, label: str) -> dict:
        vals = [r.get("timing", {}).get(key) for r in runs]
        vals = [v for v in vals if v is not None]
        if not vals:
            return {}
        return {f"{label}_mean_s": round(float(np.mean(vals)), 2),
                f"{label}_std_s":  round(float(np.std(vals)),  2),
                f"{label}_range":  f"{min(vals):.1f}–{max(vals):.1f}"}

    timing: dict[str, Any] = {}
    timing.update(timing_block("vlm_s",        "vlm_inference"))
    timing.update(timing_block("validation_s",  "validation"))
    timing.update(timing_block("execution_s",   "execution"))
    timing.update(timing_block("total_s",       "total_pipeline"))
    metrics["timing"] = timing

    return metrics


# ── Report formatter ──────────────────────────────────────────────────────────

def format_report(metrics: dict[str, Any]) -> str:
    lines = ["=" * 72,
             "  TASK 1 — COLOR SORTING  |  EVALUATION REPORT",
             f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             "=" * 72]

    def _fmt_val(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    def _section(title: str, data: Any, indent: int = 0) -> None:
        pad = "  " * indent
        if isinstance(data, dict):
            lines.append(f"{pad}{'─'*60}")
            lines.append(f"{pad}{title.upper()}")
            lines.append(f"{pad}{'─'*60}")
            for k, v in data.items():
                if isinstance(v, dict):
                    _section(k, v, indent + 1)
                elif isinstance(v, list):
                    lines.append(f"{pad}  {k:<45} {v}")
                else:
                    lines.append(f"{pad}  {k:<45} {_fmt_val(v)}")
        else:
            lines.append(f"{pad}  {title:<45} {_fmt_val(data)}")

    for section, data in metrics.items():
        _section(section, data)

    lines.append("=" * 72)
    return "\n".join(lines)


# ── Watcher ───────────────────────────────────────────────────────────────────

class Watcher:
    """Watches logs/ and prints run summaries as they arrive.

    Tracks captured runs by filename in a manifest file. On restart,
    only runs listed in the manifest are reloaded. Runs created while
    the collector was NOT running are never picked up.
    """

    _MANIFEST = pathlib.Path("logs/.collector_manifest.json")

    def __init__(self, logs_dir: pathlib.Path) -> None:
        self.logs_dir = logs_dir
        self.runs: list[dict] = []
        self._captured: set[str] = set()  # filenames captured in any session

        # Load manifest from previous sessions
        try:
            self._captured = set(json.loads(self._MANIFEST.read_text(encoding="utf-8")))
        except Exception:
            self._captured = set()

        # Track which files exist right now — anything new since last session
        # that is NOT in the manifest was created while collector was off.
        if logs_dir.exists():
            self._existing_at_start: set[str] = {f.name for f in logs_dir.glob("run_*.json")}
        else:
            self._existing_at_start = set()

        self._seen_this_session: set[str] = set()

    def load_previous(self) -> list[dict]:
        """Load runs from previous sessions that are in the manifest."""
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
                    print(f"  ⚠ {fname}: {e}")
        return loaded

    def scan(self) -> list[dict]:
        """Pick up NEW files that appeared after the watcher started."""
        if not self.logs_dir.exists():
            return []
        new = []
        for f in sorted(self.logs_dir.glob("run_*.json")):
            if f.name in self._seen_this_session:
                continue
            # Skip files that existed at startup but are NOT in the manifest
            # — those were created while the collector was off.
            if f.name in self._existing_at_start and f.name not in self._captured:
                self._seen_this_session.add(f.name)
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                data["_file"] = f.name
                new.append(data)
                self._seen_this_session.add(f.name)
                self._captured.add(f.name)
                self._save_manifest()
            except Exception as e:
                print(f"  ⚠ {f.name}: {e}")
        return new

    def _save_manifest(self) -> None:
        """Write the set of captured filenames to disk."""
        try:
            self._MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            self._MANIFEST.write_text(
                json.dumps(sorted(self._captured), indent=2), encoding="utf-8"
            )
        except Exception as e:
            print(f"  ⚠ Could not save manifest: {e}")

    @staticmethod
    def print_run(run: dict, idx: int) -> None:
        ts    = run.get("timestamp", "?")
        vlm   = run.get("vlm_task_count", "?")
        sem   = run.get("semantic_ok",    "?")
        feas  = run.get("feasibility_ok", "?")
        nc    = run.get("n_consensus_runs", 1)
        mode  = "VISION" if run.get("vision_only") else "EXEC"
        ok    = "✓" if run.get("completed") else "✗"
        s     = run.get("execution_success", 0)
        t     = run.get("execution_total",   0)
        ex    = f" exec:{s}/{t}" if "execution" in run else ""
        err   = run.get("error")
        skip  = " NO-VAL" if run.get("skip_validation") else ""
        print(f"{ok} Run {idx:>3} | {ts} | {mode:<6}{skip} | N={nc} | "
              f"VLM:{vlm} sem:{sem} feas:{feas}{ex}"
              + (f"  ⚠ {err}" if err else ""))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1 evaluation collector")
    parser.add_argument("--ground-truth", type=str, required=False,
                        default=str(pathlib.Path(__file__).parent / "ground_truth.json"),
                        help="Path to ground_truth.json")
    parser.add_argument("--logs-dir",   type=str, default="logs")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--clear", action="store_true",
                        help="Delete all log files and exit")
    parser.add_argument("--delete-last", action="store_true",
                        help="Delete the most recent log file and exit")
    args = parser.parse_args()

    logs_dir = pathlib.Path(args.logs_dir)

    if args.clear:
        files = list(logs_dir.glob("run_*.json"))
        for f in files:
            f.unlink()
        manifest = logs_dir / ".collector_manifest.json"
        if manifest.exists():
            manifest.unlink()
        print(f"✓ Deleted {len(files)} log files and manifest.")
        return

    if args.delete_last:
        files = sorted(logs_dir.glob("run_*.json"), key=lambda f: f.stat().st_mtime)
        if not files:
            print("✗ No log files found.")
            return
        latest = files[-1]
        # Show a summary of what will be deleted
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
            ts   = data.get("timestamp", "?")
            mode = "VISION" if data.get("vision_only") else "EXEC"
            skip = " NO-VAL" if data.get("skip_validation") else ""
            nc   = data.get("n_consensus_runs", 1)
            vlm  = data.get("vlm_task_count", "?")
            print(f"Last entry: {ts} | {mode}{skip} | N={nc} | VLM:{vlm}")
        except Exception:
            print(f"Last entry: {latest.name}")
        # Remove from manifest
        manifest_path = logs_dir / ".collector_manifest.json"
        try:
            manifest = set(json.loads(manifest_path.read_text(encoding="utf-8")))
            manifest.discard(latest.name)
            manifest_path.write_text(json.dumps(sorted(manifest), indent=2), encoding="utf-8")
        except Exception:
            pass
        latest.unlink()
        print(f"✓ Deleted {latest.name}")
        return

    # Ground truth
    gt_objects: list[dict] = []
    gt_path = pathlib.Path(args.ground_truth)
    if not gt_path.exists():
        print(f"✗ Ground truth not found: {gt_path}")
        print("  Create a ground_truth.json, e.g.:")
        print('  {"task_type": 1, "objects": [{"color": "red", "target": "red container"}, ...]}')
        sys.exit(1)
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_objects = gt.get("objects", [])
    colors = [g["color"] for g in gt_objects]
    print(f"Ground truth: {len(gt_objects)} objects — {', '.join(colors)}")

    scene_hint = {
        1: "1-color triple",
        2: "2-color duplicate",
        3: "3-color spread",
    }.get(len(set(colors)), "custom")
    print(f"Scene type inferred: {scene_hint}")
    print()

    w = Watcher(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Reload runs from previous sessions that were captured by the collector
    previous = w.load_previous()
    if previous:
        w.runs.extend(previous)
        print(f"Loaded {len(previous)} previously captured run(s):")
        for i, r in enumerate(previous):
            w.print_run(r, i + 1)
        print("─" * 60)

    n_skipped = len(w._existing_at_start) - len(w._existing_at_start & w._captured)
    if n_skipped > 0:
        print(f"Skipping {n_skipped} run(s) created while collector was off.")

    print(f"Watching {logs_dir}/ — run main.py and press Execute.")
    print("Only runs created from NOW will be collected.")
    print("Ctrl-C when done → computes evaluation.")
    print("─" * 60)
    print(f"{'Run':>4} | {'Timestamp':<14} | {'Mode':<13} | {'N':>3} | {'VLM/sem/feas'}")
    print("─" * 60)

    stop = False

    def sig(s, f):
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
    print("=" * 60)
    print(f"  {n} runs collected — computing Task 1 evaluation...")
    print("=" * 60)

    if n == 0:
        print("No runs. Nothing to compute.")
        return

    # Show ground truth usage summary
    n_embedded = sum(1 for r in w.runs if r.get("ground_truth"))
    n_fallback = n - n_embedded
    if n_embedded > 0:
        print(f"  {n_embedded} run(s) with embedded ground truth")
    if n_fallback > 0:
        print(f"  {n_fallback} run(s) using current ground_truth.json as fallback")

    metrics = compute_task1_metrics(w.runs, gt_objects)
    report  = format_report(metrics)

    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = pathlib.Path(args.output_dir) / f"task1_eval_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    (out_dir / "all_runs.json").write_text(
        json.dumps(w.runs, indent=2, default=str), encoding="utf-8")
    (out_dir / "report.txt").write_text(report, encoding="utf-8")

    print(f"\n✓ Evaluation saved to {out_dir}/")
    print(f"  report.txt / metrics.json / all_runs.json")


if __name__ == "__main__":
    main()