# Task 2 Evaluation Trial Matrix

Total: **36 runs** (4 per scene × 9 scenes). Two-stage inspection ON for all.
All scenes: **vision-only** mode (use recorded datasets or live camera, no motion).
Backend: Qwen 2.5 72B for both Stage 1 and Stage 2.

## Scene definitions

| Scene | Cylinder 1 | Cylinder 2 | Cylinder 3 |
|-------|------------|------------|------------|
| A     | good       | cam        | hole       |
| B     | good       | d_shape    | groove     |
| C     | good       | missing_top_arc | wrong_color |

Assign distinct colours (red, blue, green) to the three cylinders in each scene.
Randomise position within the workspace between runs.

## Run matrix

| #  | Scene | GUI Consensus | Two-stage | Mode        | Runs |
|----|-------|---------------|-----------|-------------|------|
| 1  | A     | N=1           | ON        | Vision Only | 4    |
| 2  | A     | N=3           | ON        | Vision Only | 4    |
| 3  | A     | N=5           | ON        | Vision Only | 4    |
| 4  | B     | N=1           | ON        | Vision Only | 4    |
| 5  | B     | N=3           | ON        | Vision Only | 4    |
| 6  | B     | N=5           | ON        | Vision Only | 4    |
| 7  | C     | N=1           | ON        | Vision Only | 4    |
| 8  | C     | N=3           | ON        | Vision Only | 4    |
| 9  | C     | N=5           | ON        | Vision Only | 4    |

## Sample counts (balanced)

Every defect type gets exactly **4 samples per consensus level** = 12 total.
Good cylinders: 4 × 9 = 36 samples (one per trial).

## Important: update ground_truth.json per scene

Before each set of 4 runs in a given scene, update ``ground_truth.json`` to
match the scene composition. Example for Scene A:

```json
{
  "task_type": 2,
  "objects": [
    {"color": "red",   "condition": "good",      "defect_type": null,  "target": "red container"},
    {"color": "blue",  "condition": "defective", "defect_type": "cam", "target": "reject container"},
    {"color": "green", "condition": "defective", "defect_type": "hole","target": "reject container"}
  ]
}
```

Each run embeds a snapshot of ``ground_truth.json`` into its log, so the
collector scores each run against the GT that was active at execution time.

## Collector usage

```
python3 collector_task2.py
# ... run your trials ...
# Ctrl-C when done → writes report.txt / metrics.json / all_runs.json to results/
```

## Note on consensus semantics

When Two-stage Inspect is ON, the GUI consensus value drives **Stage 2** only
(the per-cylinder inspection call runs N times and votes). Stage 1 (scene
parse + bounding boxes) always runs exactly once. Voting rules:

- **Condition (good / defective)**: majority wins; defaults to ``good`` if
  neither reaches the min-votes threshold (matches the "missed = good"
  policy used by the collector).
- **Defect type**: among the defective-voting runs, pick the most common
  label; tie-break by summed confidence, then alphabetically.
- **Inspection failure**: if fewer than ``min_votes`` calls succeed, the
  whole cylinder is marked as an inspection failure.
