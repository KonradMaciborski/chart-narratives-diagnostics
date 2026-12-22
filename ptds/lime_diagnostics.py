"""Held-out LIME fidelity and field attribution summaries (Sections 4.6 and 5.7)."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def fidelity(rows):
    return {"records": len(rows), "median_r2": median(r["r2"] for r in rows),
            "r2_below_0.5": sum(r["r2"] < 0.5 for r in rows)}


def analyze(rows, records):
    if sorted(r["record"] for r in rows) != list(range(len(records))):
        raise ValueError("Expected one explanation per PTDS record")
    by_class = defaultdict(list)
    fields = ("caption", "statement", "description")
    shares = defaultdict(list)
    lengths = defaultdict(list)
    top = defaultdict(list)
    for r in rows:
        if r["rep"] != 0 or r["label"] != records[r["record"]]["manip_class"]:
            raise ValueError(f"Unexpected repetition or class for record {r['record']}")
        by_class[r["label"]].append(r)
        weights = r["weights"]
        total = sum(abs(w) for _, _, w in weights)
        if len(weights) < 10 or not total or any(f not in fields for _, f, _ in weights):
            raise ValueError(f"Invalid attribution weights for record {r['record']}")
        ranked = sorted(weights, key=lambda x: -abs(x[2]))[:10]
        for field in fields:
            values = [abs(w) for _, f, w in weights if f == field]
            shares[field].append(sum(values) / total)
            lengths[field].append(len(values))
            top[field].append(sum(f == field for _, f, _ in ranked) / 10)
    # Ratio of field means, with equal weight per record.
    norm = {f: mean(shares[f]) / mean(lengths[f]) for f in fields}
    return {
        "overall": fidelity(rows),
        "by_class": {c: fidelity(group) for c, group in by_class.items()},
        "fields": {f: {"mean_absolute_weight_share": mean(shares[f]),
                       "mean_occurrences": mean(lengths[f]), "mean_top10_pct": mean(top[f]) * 100,
                       "length_normalized_share": norm[f]} for f in fields},
        "statement_to_field_ratio": {f: norm["statement"] / norm[f] for f in ("caption", "description")},
    }


if __name__ == "__main__":
    records = json.loads((ROOT / "data/ptds_text.json").read_text(encoding="utf8"))
    with (ROOT / "results/lime_heldout.jsonl").open(encoding="utf8") as source:
        print(json.dumps(analyze(list(map(json.loads, source)), records), indent=2))
