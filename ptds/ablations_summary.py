"""Summary of ablations_cv.py: macro-F1 per configuration (mean +- sd over folds), paired difference to "full" and to
BERT on the statement alone (bert_inputs.py, same folds and seeds), probes of the full model, and LIME weights by field."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
y = np.array([r["manip_class"] for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))]); L = np.unique(y)
F = lambda te, p: f1_score(y[te], p, average="macro", labels=L, zero_division=0)
A = [json.loads(l) for l in (RESULTS / "ablations_folds.jsonl").read_text(encoding="utf8").splitlines()]
S = defaultdict(dict)
for d in A: S[d["config"]][d["rep"], d["fold"]] = (accuracy_score(y[d["test"]], d["pred"]), F(d["test"], d["pred"]))
for d in map(json.loads, (RESULTS / "bert_inputs_folds.jsonl").read_text(encoding="utf8").splitlines()):
    if d["split"] == "grouped": S["BERT " + d["input"]][d["rep"], d["fold"]] = (accuracy_score(y[d["test"]], d["pred"]), F(d["test"], d["pred"]))
def diff(a, b):
    K = sorted(set(S[a]) & set(S[b])); d = np.array([S[a][k][1] - S[b][k][1] for k in K]); n = len(d)
    se = np.sqrt((1 / n + .25) * d.var(ddof=1)); q = stats.t.ppf(.975, n - 1) * se
    return dict(n=n, diff=d.mean(), lo=d.mean() - q, hi=d.mean() + q, p=2 * stats.t.sf(abs(d.mean() / se), n - 1))
out = {"configs": {}, "probes": {}, "lime": {}}
for c, v in S.items():
    a, f = np.array(list(v.values())).T
    out["configs"][c] = dict(folds=len(a), acc=a.mean(), acc_sd=a.std(ddof=1), f1=f.mean(), f1_sd=f.std(ddof=1),
                             vs_full=diff(c, "full") if c != "full" else None, vs_statement=diff(c, "BERT statement"))
P = defaultdict(list)
for d in A:
    if "probes" in d:
        P["clean"].append((F(d["test"], d["pred"]), accuracy_score(y[d["test"]], d["pred"])))
        for n, p in d["probes"].items():
            P[n].append((F(d["test"], p), accuracy_score(y[d["test"]], p), np.mean(np.array(p) != np.array(d["pred"]))))
out["probes"] = {n: dict(folds=len(v), f1=np.mean([x[0] for x in v]), acc=np.mean([x[1] for x in v]), changed=np.mean([x[2] for x in v]) if len(v[0]) > 2 else 0) for n, v in P.items()}
Lr = [json.loads(l) for l in (RESULTS / "lime_heldout.jsonl").read_text(encoding="utf8").splitlines()]
for fld in ("caption", "statement", "description"):
    out["lime"][fld] = dict(share_abs=np.mean([sum(abs(w) for _, f, w in r["weights"] if f == fld) / max(1e-12, sum(abs(w) for *_, w in r["weights"])) for r in Lr]),
                            share_top10=np.mean([sum(f == fld for _, f, _ in sorted(r["weights"], key=lambda q: -abs(q[2]))[:10]) / 10 for r in Lr]),
                            words=np.mean([sum(f == fld for _, f, _ in r["weights"]) for r in Lr]))
tok = defaultdict(list)
for r in Lr:
    for w, f, v in r["weights"]: tok[r["label"], w.lower(), f].append(v)
out["lime_top"] = {c: [(w, f, round(float(np.mean(v)), 3), len(v)) for (k, w, f), v in sorted(tok.items(), key=lambda kv: -np.mean(kv[1])) if k == c and len(v) >= 3][:8] for c in L}
(RESULTS / "ablations_results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf8")
for c, v in sorted(out["configs"].items(), key=lambda kv: -kv[1]["f1"]):
    print(f"{c:32s} n={v['folds']:2d} acc {v['acc']:.3f} F1 {v['f1']:.3f}+-{v['f1_sd']:.3f}", "| vs full %+.3f [%+.3f,%+.3f]" % (v["vs_full"]["diff"], v["vs_full"]["lo"], v["vs_full"]["hi"]) if v["vs_full"] else "", "| vs statement %+.3f [%+.3f,%+.3f]" % (v["vs_statement"]["diff"], v["vs_statement"]["lo"], v["vs_statement"]["hi"]))
for n, v in out["probes"].items(): print(f"  probe {n:30s} F1 {v['f1']:.3f} acc {v['acc']:.3f} changed {v['changed']:.3f}")
for f, v in out["lime"].items(): print("  LIME", f, {k: round(x, 3) for k, x in v.items()})
for c, v in out["lime_top"].items(): print("  top", c, v)
