"""Partial-input tests on ChartCheck (Akhtar et al., Findings of ACL 2024): does the claim alone predict the verdict?

Data: https://github.com/mubasharaak/ChartCheck, data/ChartCheck_final (no license stated: do not redistribute).
Official splits: train -> t1 (test.json, charts shared with train) and t2 (test_two.json, charts not seen in training).
The explanation field is never used. All settings were fixed before the first run; the validation set is not used.
BERT: bert-base-uncased, AdamW 2e-5, weight decay 0.01, clipping 1.0, batch 16, 3 epochs, 5 seeds.
95% intervals for accuracy: bootstrap over charts (10000 samples); for BERT the accuracy is averaged over seeds.
Usage: python chartcheck_inputs.py [bert]
"""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
def load(f):
    D = json.loads((DATA / "chartcheck" / f).read_text(encoding="utf8"))
    return dict(claim=np.array([str(d["claim"]) for d in D], dtype=object), caption=np.array([str(d["caption"]) for d in D], dtype=object),
                y=np.array([str(d["label"]).upper() == "TRUE" for d in D]).astype(int), g=np.array([d["chart_img"] for d in D]))
TR, TE = load("train.json"), {"t1": load("test.json"), "t2": load("test_two.json")}
for S in (TR, *TE.values()): S["both"] = np.array([a + " " + b for a, b in zip(S["caption"], S["claim"])], dtype=object)

def result(S, P):
    P = np.atleast_2d(P); ok = (P == S["y"]).mean(0); _, gi = np.unique(S["g"], return_inverse=True)
    num, den = np.bincount(gi, ok), np.bincount(gi)
    ix = np.random.default_rng(0).integers(0, len(den), (10000, len(den))); b = num[ix].sum(1) / den[ix].sum(1)
    F = [f1_score(S["y"], p, average="macro") for p in P]
    return dict(n=len(ok), charts=len(den), runs=len(P), acc=ok.mean(), lo=np.percentile(b, 2.5), hi=np.percentile(b, 97.5), f1=np.mean(F),
                acc_by_run=(P == S["y"]).mean(1).round(4).tolist())

def linear():
    tfidf = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LogisticRegression(C=10, class_weight="balanced", max_iter=5000))
    length = lambda: make_pipeline(FunctionTransformer(lambda x: np.array([[len(s.split())] for s in x], float)), StandardScaler(),
                                   LogisticRegression(class_weight="balanced", max_iter=5000))
    C = {"constant": ("claim", lambda: DummyClassifier(strategy="most_frequent")), "length": ("claim", length), "tf-idf caption": ("caption", tfidf),
         "tf-idf claim": ("claim", tfidf), "tf-idf caption+claim": ("both", tfidf)}
    out = {}
    for n, (k, m) in C.items():
        c = m().fit(TR[k], TR["y"]); out[n] = {s: result(S, c.predict(S[k])) for s, S in TE.items()}
    return out

def bert():
    import torch
    from transformers import AutoTokenizer, BertModel
    M, OUT = "bert-base-uncased", RESULTS / "chartcheck_bert_runs.jsonl"; tok = AutoTokenizer.from_pretrained(M)
    txt = {"BERT claim": lambda S: ["claim: " + c for c in S["claim"]],
           "BERT caption+claim": lambda S: [f"caption: {a} claim: {c}" for a, c in zip(S["caption"], S["claim"])]}
    enc = lambda b: tok(b, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
    done = {(d["seed"], d["input"]) for d in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for seed in range(5):
        for name, fn in txt.items():
            if (seed, name) in done: continue
            t0 = time.time(); torch.manual_seed(seed); rng = np.random.default_rng(seed); X = fn(TR)
            net = torch.nn.ModuleDict(dict(b=BertModel.from_pretrained(M), h=torch.nn.Linear(768, 2))).cuda(); drop = torch.nn.Dropout(0.1)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01); sc = torch.amp.GradScaler("cuda"); net.train(); ls = []
            for _ in range(3):
                o = rng.permutation(len(X)); tot = 0
                for i in range(0, len(o), 16):
                    b = o[i:i + 16]; opt.zero_grad()
                    e = enc([X[j] for j in b]); ty = torch.tensor(TR["y"][b]).cuda()
                    m = 16 if e["input_ids"].shape[1] <= 160 else 4  # long batches in parts (same gradient, fits in 4 GB)
                    for q in range(0, len(b), m):
                        with torch.autocast("cuda", dtype=torch.float16):
                            z = net["h"](drop(net["b"](**{k: v[q:q + m] for k, v in e.items()}).last_hidden_state[:, 0]))
                        l = torch.nn.functional.cross_entropy(z.float(), ty[q:q + m], reduction="sum") / len(b)
                        tot += l.item() * len(b); sc.scale(l).backward()
                    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
                ls.append(round(tot / len(X), 4))
            net.eval(); pr = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for s, S in TE.items():
                    x = fn(S); pr[s] = np.concatenate([net["h"](net["b"](**enc(x[i:i + 32])).last_hidden_state[:, 0]).argmax(1).cpu().numpy() for i in range(0, len(x), 32)]).tolist()
            with OUT.open("a") as f: f.write(json.dumps(dict(seed=seed, input=name, train_loss=ls, pred=pr)) + "\n")
            print(seed, name, ls, {s: round(float(np.mean(np.array(pr[s]) == TE[s]["y"])), 4) for s in pr}, f"{time.time() - t0:.0f}s", flush=True)
    D = [json.loads(l) for l in OUT.read_text().splitlines()]
    return {n: {s: result(S, np.array([d["pred"][s] for d in D if d["input"] == n])) for s, S in TE.items()} for n in txt}

J = RESULTS / "chartcheck_results.json"; out = json.loads(J.read_text()) if J.exists() else {}
out.update(bert() if "bert" in sys.argv else linear()); J.write_text(json.dumps(out, indent=1))
for n, r in out.items(): print(f"{n:22s}", "  ".join(f"{s} acc {v['acc']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] F1 {v['f1']:.3f}" for s, v in r.items()))
