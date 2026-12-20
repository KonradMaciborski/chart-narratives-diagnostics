"""Summary of bert_inputs_folds.jsonl: mean and sd over folds, and the paired difference between inputs.
The interval uses the corrected resampled t-test of Nadeau and Bengio, because training sets overlap between folds."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
y = np.array([r["manip_class"] for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))])
D = [json.loads(l) for l in (RESULTS / "bert_inputs_folds.jsonl").read_text(encoding="utf8").splitlines()]
out = {}
for split in ("grouped", "ungrouped"):
    f1 = {}
    for name in ("statement", "caption+statement"):
        d = sorted((x for x in D if x["split"] == split and x["input"] == name), key=lambda x: (x["rep"], x["fold"]))
        A = np.array([accuracy_score(y[x["test"]], x["pred"]) for x in d])
        F = np.array([f1_score(y[x["test"]], x["pred"], average="macro", labels=np.unique(y), zero_division=0) for x in d])
        B = np.array([f1_score(y[x["test"]] == "Neutral", np.array(x["pred"]) == "Neutral", average="macro") for x in d])
        f1[name] = F
        out[f"{split} | {name}"] = dict(folds=len(d), acc=A.mean(), acc_sd=A.std(ddof=1), f1=F.mean(), f1_sd=F.std(ddof=1), f1_min=F.min(), f1_bin=B.mean(), f1_bin_sd=B.std(ddof=1))
    n = min(map(len, f1.values()))
    diff = f1["statement"][:n] - f1["caption+statement"][:n]
    se = np.sqrt((1 / n + 1 / 4) * diff.var(ddof=1)); q = stats.t.ppf(.975, n - 1)
    out[f"{split} | difference"] = dict(folds=n, mean=diff.mean(), lo=diff.mean() - q * se, hi=diff.mean() + q * se, p=2 * stats.t.sf(abs(diff.mean() / se), n - 1))
(RESULTS / "bert_inputs_results.json").write_text(json.dumps(out, indent=1), encoding="utf8")
for k, v in out.items(): print(k, {a: round(float(b), 4) for a, b in v.items()})
