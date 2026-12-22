"""PTDS source, length, chart sharing and bracketed markers (Section 3)."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def describe(rows):
    markers = [re.findall(r"\[\d+\]", r["story"] or "") for r in rows]
    return {
        "records": len(rows),
        "mean_words": mean(len((r["story"] or "").split()) for r in rows),
        "records_with_numeric_marker": sum(bool(m) for m in markers),
        "marker_occurrences": Counter(m for matches in markers for m in matches),
    }


def analyze(records):
    charts = defaultdict(list)
    classes = defaultdict(list)
    for r in records:
        charts[r["chart_img"]].append(r)
        classes[r["manip_class"]].append(r)
    deceptive = [r for r in records if r["manip_class"] != "Neutral"]
    return {
        "records": len(records),
        "charts": len(charts),
        "charts_by_record_count": Counter(len(rows) for rows in charts.values()),
        "charts_with_both_sources": sum(
            len({r["manip_class"] == "Neutral" for r in rows}) == 2 for rows in charts.values()
        ),
        "charts_with_different_raw_captions": sum(
            len({r["caption"] for r in rows}) > 1 for rows in charts.values()
        ),
        "by_class": {label: describe(rows) for label, rows in classes.items()},
        "all_deceptive": describe(deceptive),
    }


if __name__ == "__main__":
    records = json.loads((ROOT / "data/ptds_text.json").read_text(encoding="utf8"))
    print(json.dumps(analyze(records), indent=2, sort_keys=True))
