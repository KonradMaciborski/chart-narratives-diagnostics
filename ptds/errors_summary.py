"""Errors on unseen records: confusion matrices of the full pipeline and of BERT on the statement alone, over the same 25 folds
(repeats 0-4 of the grouped split). Every prediction comes from a model that did not see the record in training."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
y = np.array([r["manip_class"] for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))]); L = np.unique(y)
A = [json.loads(l) for l in (RESULTS / "ablations_folds.jsonl").read_text(encoding="utf8").splitlines()]
B = [json.loads(l) for l in (RESULTS / "bert_inputs_folds.jsonl").read_text(encoding="utf8").splitlines()]
runs = {"full pipeline": [d for d in A if d["config"] == "full"],
        "BERT, statement alone": [d for d in B if d["split"] == "grouped" and d["input"] == "statement" and d["rep"] < 5]}
for name, D in runs.items():
    t = np.concatenate([y[d["test"]] for d in D]); p = np.concatenate([d["pred"] for d in D])
    print(f"{name}: {len(D)} folds, {len(t)} predictions, error rate {np.mean(t != p):.3f}")
    print("rows: true class, columns: predicted class", [str(c) for c in L])
    for c, row in zip(L, confusion_matrix(t, p, labels=L)): print(f"  {c:20s}", row.tolist())
