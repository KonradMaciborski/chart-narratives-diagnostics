"""Are the three deceptive classes of PTDS separable when the source of the statements is constant?

Only the 150 deceptive statements are used. All were generated with GPT-4.1 mini from one prompt, so a difference
between sources (GPT vs ChartCheck) cannot help the classifier. All records of a chart stay in one fold.
Linear models: 5 folds x 20 repeats. BERT (same settings as bert_inputs.py): 5 folds x 10 repeats, resumable.
Usage: python same_source.py [bert]
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
R = [r for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8")) if r["manip_class"] != "Neutral"]
sta = np.array([r["story"] or "" for r in R], dtype=object)
cap = np.array([r["caption"] or "" for r in R], dtype=object)
y = np.array([r["manip_class"] for r in R]); g = np.array([r["chart_img"] for r in R]); L = np.unique(y)
CUES = re.compile(r"\b(caus(e|es|ed|ing)|lead(s|ing)?\s+to|led\s+to|driv(e|es|ing|en)|drove|result(s|ed|ing)?\s+in"
                  r"|disasters?|terrifying|deadly)\b", re.I)  # identical to text_baselines.py
masked = np.array([CUES.sub(" ", s) for s in sta], dtype=object)
splits = lambda k: StratifiedGroupKFold(5, shuffle=True, random_state=k).split(y, y, g)

def score(P):
    A = [accuracy_score(y[te], p) for te, p in P]
    F = [f1_score(y[te], p, average="macro", labels=L, zero_division=0) for te, p in P]
    return dict(acc=np.mean(A), acc_sd=np.std(A, ddof=1), f1=np.mean(F), f1_sd=np.std(F, ddof=1), folds=len(F))

def linear():
    tfidf = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                  LogisticRegression(C=10, class_weight="balanced", max_iter=5000))
    length = lambda: make_pipeline(FunctionTransformer(lambda x: np.array([[len(s.split())] for s in x], float)),
                                   StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
    C = {"constant": (sta, lambda: DummyClassifier(strategy="most_frequent")), "statement length": (sta, length),
         "caption": (cap, tfidf), "statement": (sta, tfidf), "statement, cues deleted": (masked, tfidf)}
    return {n: score([(te, m().fit(X[tr], y[tr]).predict(X[te])) for k in range(20) for tr, te in splits(k)]) for n, (X, m) in C.items()}

def bert():
    import torch
    from transformers import AutoTokenizer, BertModel
    OUT = RESULTS / "same_source_bert_folds.jsonl"; M = "bert-base-uncased"
    tok = AutoTokenizer.from_pretrained(M); t = np.searchsorted(L, y); X = ["story: " + s for s in sta]
    enc = lambda b: tok(b, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
    done = {(d["rep"], d["fold"]) for d in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for rep in range(10):
        for k, (tr, te) in enumerate(splits(rep)):
            if (rep, k) in done: continue
            t0 = time.time(); seed = 1000 * rep + k; torch.manual_seed(seed); rng = np.random.default_rng(seed)
            net = torch.nn.ModuleDict(dict(b=BertModel.from_pretrained(M), h=torch.nn.Linear(768, 3))).cuda()
            drop = torch.nn.Dropout(0.1)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01); sc = torch.amp.GradScaler("cuda")
            w = len(tr) / (3 * np.bincount(t[tr], minlength=3)); lf = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).cuda())
            net.train()
            for _ in range(8):
                o = rng.permutation(tr)
                for i in range(0, len(o), 4):
                    b = o[i:i + 4]; opt.zero_grad()
                    with torch.autocast("cuda", dtype=torch.float16):
                        z = net["h"](drop(net["b"](**enc([X[j] for j in b])).last_hidden_state[:, 0]))
                    sc.scale(lf(z.float(), torch.tensor(t[b]).cuda())).backward(); sc.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                p = net["h"](net["b"](**enc([X[j] for j in te])).last_hidden_state[:, 0]).argmax(1).cpu().numpy()
            with OUT.open("a") as f: f.write(json.dumps(dict(rep=rep, fold=k, test=te.tolist(), pred=L[p].tolist())) + "\n")
            print(rep, k, round(float(np.mean(p == t[te])), 3), f"{time.time() - t0:.0f}s", flush=True)
    return score([(np.array(d["test"]), np.array(d["pred"])) for d in map(json.loads, OUT.read_text().splitlines())])

J = RESULTS / "same_source_results.json"; out = json.loads(J.read_text()) if J.exists() else {}
out.update({"BERT statement": bert()} if "bert" in sys.argv else linear())
J.write_text(json.dumps(out, indent=1))
for n, r in out.items(): print(f"{n:26s} acc {r['acc']:.3f}±{r['acc_sd']:.3f}  F1 {r['f1']:.3f}±{r['f1_sd']:.3f} ({r['folds']})".replace("±", "+-"))
