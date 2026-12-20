"""Summary of two_stream_cv.py: mean +- sd over folds and paired differences with a corrected resampled t-test."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
y = np.array([r["manip_class"] for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))]); L = np.unique(y)
def load(f, key, keep=lambda d: True):
    S = {}
    for d in map(json.loads, (RESULTS / f).read_text(encoding="utf8").splitlines()):
        if keep(d):
            yt, p = y[d["test"]], d["pred"]
            S.setdefault(d[key], {})[d["rep"], d["fold"]] = (accuracy_score(yt, p), f1_score(yt, p, average="macro", labels=L, zero_division=0), tuple(d["test"]))
    return S
S = load("two_stream_folds.jsonl", "mode"); B = load("bert_inputs_folds.jsonl", "input", lambda d: d["split"] == "grouped")
S["full BERT, caption+statement"] = B["caption+statement"]
out = {"models": {}, "differences_f1": {}}
for m, d in S.items():
    a, f = np.array([v[:2] for v in d.values()]).T
    out["models"][m] = dict(folds=len(a), acc=a.mean(), acc_sd=a.std(ddof=1), f1=f.mean(), f1_sd=f.std(ddof=1))
for a, b in (("text", "both"), ("both", "image"), ("full BERT, caption+statement", "both"), ("full BERT, caption+statement", "text")):
    K = sorted(set(S[a]) & set(S[b])); assert all(S[a][k][2] == S[b][k][2] for k in K)
    d = np.array([S[a][k][1] - S[b][k][1] for k in K]); n = len(d)
    se = np.sqrt((1 / n + 0.25) * d.var(ddof=1)); q = stats.t.ppf(.975, n - 1) * se
    out["differences_f1"][f"{a} - {b}"] = dict(n=n, diff=d.mean(), lo=d.mean() - q, hi=d.mean() + q, p=2 * stats.t.sf(abs(d.mean() / se), n - 1))
(RESULTS / "two_stream_results.json").write_text(json.dumps(out, indent=1))
for p in out.values():
    for k, v in p.items(): print(k, {a: round(float(b), 3) for a, b in v.items()})
