# Accuracy on ChartCheck t1/t2 (mean over seeds), 95% bootstrap over charts (as chartcheck_inputs.py).
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
def load(f):
    D = json.loads((DATA / "chartcheck" / f).read_text(encoding="utf8"))
    return dict(y=np.array([str(d["label"]).upper() == "TRUE" for d in D]).astype(int), g=np.array([d["chart_img"] for d in D]))
TE = {"t1": load("test.json"), "t2": load("test_two.json")}
def result(S, P):  # same as chartcheck_inputs.py
    P = np.atleast_2d(P); ok = (P == S["y"]).mean(0); _, gi = np.unique(S["g"], return_inverse=True)
    num, den = np.bincount(gi, ok), np.bincount(gi)
    ix = np.random.default_rng(0).integers(0, len(den), (10000, len(den))); b = num[ix].sum(1) / den[ix].sum(1)
    return ok.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5), np.mean([f1_score(S["y"], p, average="macro") for p in P]), (P == S["y"]).mean(1).round(3).tolist()
for fname in ["chartcheck_full_runs.jsonl"]:
    R = [json.loads(l) for l in open(RESULTS / fname)]
    keys = sorted({(r["model"], r["input"]) for r in R}, key=str)
    print("==", fname)
    for k in keys:
        rs = [r for r in R if (r["model"], r["input"]) == k]
        out = []
        for s in ("t1", "t2"):
            a, lo, hi, f1, by = result(TE[s], np.array([r["pred"][s] for r in rs]))
            out.append(f"{s} {a:.3f} [{lo:.3f}, {hi:.3f}] F1 {f1:.3f} runs {by}")
        print(k, len(rs), "seeds |", " | ".join(out))
