"""Shallow text baselines on PTDS with charts kept in one fold.

Data: public PTDS (https://huggingface.co/datasets/WieszczUrsynowa/PTDS-PlotTwistDataSet), text fields only.
Protocol: 5-fold stratified group cross-validation (group = chart image), repeated with 20 seeds (100 folds).
All settings are fixed in advance; nothing is tuned on the test folds.
"""
import json, re, sys
from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
R = json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))
cap = np.array([r["caption"] or "" for r in R], dtype=object)
sta = np.array([r["story"] or "" for r in R], dtype=object)
y = np.array([r["manip_class"] for r in R])
g = np.array([r["chart_img"] for r in R])
# Marker words that the PTDS codebook names for Inference and Sensationalism (Section 3.2 of the paper).
CUES = re.compile(r"\b(caus(e|es|ed|ing)|lead(s|ing)?\s+to|led\s+to|driv(e|es|ing|en)|drove|result(s|ed|ing)?\s+in"
                  r"|disasters?|terrifying|deadly)\b", re.I)
masked = np.array([CUES.sub(" ", s) for s in sta], dtype=object)

def tfidf():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                         LogisticRegression(C=10, class_weight="balanced", max_iter=5000))
def length():
    return make_pipeline(FunctionTransformer(lambda x: np.array([[len(s.split())] for s in x], float)),
                         StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
CONF = {
    "constant (Neutral)": (sta, lambda: DummyClassifier(strategy="most_frequent")),
    "statement length only": (sta, length),
    "tf-idf caption": (cap, tfidf),
    "tf-idf statement": (sta, tfidf),
    "tf-idf statement, cues masked": (masked, tfidf),
    "tf-idf caption+statement": (np.array([a + " " + b for a, b in zip(cap, sta)], dtype=object), tfidf),
}
def run(X, make, y, splitter, seeds=20):
    A, F = [], []
    for s in range(seeds):
        for tr, te in splitter(n_splits=5, shuffle=True, random_state=s).split(X, y, g if splitter is StratifiedGroupKFold else None):
            p = make().fit(X[tr], y[tr]).predict(X[te])
            A.append(accuracy_score(y[te], p)); F.append(f1_score(y[te], p, average="macro", labels=np.unique(y), zero_division=0))
    return dict(acc=np.mean(A), acc_sd=np.std(A, ddof=1), f1=np.mean(F), f1_sd=np.std(F, ddof=1), folds=len(F))

out = {"n": len(R), "charts": len(set(g)), "statements_with_cue": {c: f"{sum(bool(CUES.search(s)) for s in sta[y==c])}/{(y==c).sum()}" for c in np.unique(y)},
       "grouped": {}, "ungrouped": {}, "binary_grouped": {}}
yb = np.where(y == "Neutral", "Neutral", "Deceptive")
for k, (X, m) in CONF.items():
    out["grouped"][k] = run(X, m, y, StratifiedGroupKFold)
    out["ungrouped"][k] = run(X, m, y, StratifiedKFold)
    out["binary_grouped"][k] = run(X, m, yb, StratifiedGroupKFold)
(RESULTS / "text_baselines_results.json").write_text(json.dumps(out, indent=1), encoding="utf8")
print({k: out[k] for k in ("n", "charts", "statements_with_cue")})
for part in ("grouped", "ungrouped", "binary_grouped"):
    print(part)
    for k, r in out[part].items(): print(f"  {k:32s} acc {r['acc']:.3f}±{r['acc_sd']:.3f}  F1 {r['f1']:.3f}±{r['f1_sd']:.3f}  ({r['folds']})")
