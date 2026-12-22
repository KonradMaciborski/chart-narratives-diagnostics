"""Reconstruct Figure 3 and the prediction change rates in Section 5.6."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["Neutral", "Inference", "Sensationalism", "Oversimplification"]


def full_folds(n_records):
    """Require one held-out prediction per record per repetition."""
    with (ROOT / "results/ablations_folds.jsonl").open(encoding="utf8") as f:
        folds = [d for d in map(json.loads, f) if d["config"] == "full"]
    expected = {(r, k) for r in range(5) for k in range(5)}
    if len(folds) != len(expected) or {(d["rep"], d["fold"]) for d in folds} != expected:
        raise ValueError("Expected five complete repetitions of five full-model folds")
    for r in range(5):
        ids = [i for d in folds if d["rep"] == r for i in d["test"]]
        if sorted(ids) != list(range(n_records)):
            raise ValueError(f"Missing or duplicate test records in repetition {r}")
    return folds


def transitions(folds, probe, keep=None):
    counts = Counter()
    rates = []
    for d in folds:
        pairs = [(a, b) for i, a, b in zip(d["test"], d["pred"], d["probes"][probe], strict=True)
                 if keep is None or i in keep]
        if not pairs or any(a not in LABELS or b not in LABELS for a, b in pairs):
            raise ValueError(f"Empty fold or unexpected prediction for {probe}")
        counts.update(pairs)
        rates.append(mean(a != b for a, b in pairs))
    changed = sum(n for (a, b), n in counts.items() if a != b)
    to_sens = sum(counts[a, "Sensationalism"] for a in LABELS if a != "Sensationalism")
    return {
        "pairs": counts.total(),
        "changed": changed,
        "mean_fold_change_pct": 100 * mean(rates),
        "changed_to_sensationalism": to_sens,
        "pct_of_changes_to_sensationalism": 100 * to_sens / changed if changed else None,
        "rows_before_columns_after": [[counts[a, b] for b in LABELS] for a in LABELS],
    }


if __name__ == "__main__":
    records = json.loads((ROOT / "data/ptds_text.json").read_text(encoding="utf8"))
    folds = full_folds(len(records))
    report = {"class_order": LABELS}
    for probe in ("6 cue words", "6 neutral words"):
        report[probe] = transitions(folds, probe)
    print(json.dumps(report, indent=2))
