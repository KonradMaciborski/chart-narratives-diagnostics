# Paired differences between inputs on ChartCheck, 95% bootstrap over charts.
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
def load(f):
    D = json.loads((DATA / "chartcheck" / f).read_text(encoding="utf8"))
    return dict(y=np.array([str(d["label"]).upper() == "TRUE" for d in D]).astype(int), g=np.array([d["chart_img"] for d in D]))
TE = {"t1": load("test.json"), "t2": load("test_two.json")}
R = [json.loads(l) for l in open(RESULTS / "chartcheck_full_runs.jsonl")]
ok = lambda m, i, s: (np.array([r["pred"][s] for r in R if r["model"] == m and r["input"] == i]) == TE[s]["y"]).mean(0)
for m in ("BERT", "DeBERTa-v3"):
    for a, b in (("caption+claim+table", "caption+claim"), ("caption+claim", "claim")):
        for s in ("t1", "t2"):
            d = ok(m, a, s) - ok(m, b, s); _, gi = np.unique(TE[s]["g"], return_inverse=True)
            num, den = np.bincount(gi, d), np.bincount(gi)
            ix = np.random.default_rng(0).integers(0, len(den), (10000, len(den))); bs = num[ix].sum(1) / den[ix].sum(1)
            print(m, f"{a} - {b}", s, f"{d.mean():+.3f} [{np.percentile(bs,2.5):+.3f}, {np.percentile(bs,97.5):+.3f}]")
