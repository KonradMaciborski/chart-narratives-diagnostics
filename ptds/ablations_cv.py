"""Ablations and input probes of the MatCha->BERT pipeline on PTDS, on the folds of bert_inputs.py "grouped".

Every configuration uses the same folds, seeds and training settings as bert_inputs.py (8 epochs, batch 4, AdamW 2e-5, last epoch).
Predictions for every record are stored. Descriptions come from matcha_describe.py (a separate set for each prompt).
"full" also answers probe questions: its test inputs are changed after training and classified again (PROBES).
In repeat 0 the full model explains every test record with LIME, so each record is explained by a model that never saw it.
Usage: python ablations_cv.py first_repeat last_repeat [config ...]   ("check" as last argument: one short CPU/GPU trial, nothing saved)
"""
import json, re, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
OUT = RESULTS / "ablations_folds.jsonl"; LIME = RESULTS / "lime_heldout.jsonl"
CHECK = sys.argv[-1] == "check"; A = [a for a in sys.argv[1:] if a != "check"]; EPOCHS = 1 if CHECK else 8
R = json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))
y = np.array([r["manip_class"] for r in R]); L = np.unique(y); t = np.searchsorted(L, y); g = np.array([r["chart_img"] for r in R]); N = len(R)
cap, sta = [r["caption"] or "" for r in R], [r["story"] or "" for r in R]
D = json.loads((DATA / "matcha_descriptions.json").read_text(encoding="utf8")); P = list(D)
desc = lambda k: [D[P[k]][u] for u in g] if k < len(P) else None
CONST = "[Generic caption: Chart image with multiple data elements]"
cs = [f"caption: {c} story: {s}" for c, s in zip(cap, sta)]
add = lambda base, d: [f"{b} description: {x}" for b, x in zip(base, d)]
B, RB = "bert-base-uncased", "FacebookAI/roberta-base"
def configs():
    d = desc(0)
    yield "full", add(cs, d), B, True
    yield "description", [f"description: {x}" for x in d], B, True
    yield "caption", [f"caption: {c}" for c in cap], B, True
    yield "constant description", add(cs, [CONST] * N), B, True
    for k in (1, 2, 3): yield f"prompt {k + 1}", (add(cs, desc(k)) if desc(k) else None), B, True
    yield "full, no class weights", add(cs, d), B, False
    yield "full, RoBERTa", add(cs, d), RB, True
    yield "statement, RoBERTa", [f"story: {s}" for s in sta], RB, True
    yield "statement+description", add([f"story: {s}" for s in sta], d), B, True
CONF = {n: (x, m, w) for n, x, m, w in configs()}

# probes: words placed at the start of the description, to reduce truncation risk (see truncation_analysis.py)
CUE = ("alarming catastrophic proves certainly hoax fraud panic collapse guaranteed always never explosive crisis devastating manipulated").split()
NEU = ("monthly regional printed coloured listed upper lower left right average annual blue green wide narrow").split()
def probes():
    r = np.random.default_rng(0); d = desc(0); charts = sorted(set(g)); sh = r.permutation(len(charts))
    other = {charts[sh[i]]: charts[sh[(i + 1) % len(charts)]] for i in range(len(charts))}
    c_of = dict(zip(g, cap)); out = {"no description": add(cs, [""] * N), "description of another chart": add(cs, [D[P[0]][other[u]] for u in g]),
         "description words shuffled": add(cs, [" ".join(r.permutation(x.split())) for x in d]),
         "caption of another chart": add([f"caption: {c_of[other[u]]} story: {s}" for u, s in zip(g, sta)], d)}
    for k in (3, 6, 12, 24):
        for n, v in (("cue", CUE), ("neutral", NEU)): out[f"{k} {n} words"] = add(cs, [" ".join(r.choice(v, k)) + " " + x for x in d])
    return out
PROBES = probes()

class Net(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.enc = AutoModel.from_pretrained(m); self.drop = torch.nn.Dropout(0.1); self.head = torch.nn.Linear(768, len(L))
    def forward(self, b): return self.head(self.drop(self.enc(**b).last_hidden_state[:, 0]))
TOK = {m: AutoTokenizer.from_pretrained(m) for m in (B, RB)}

def train(x, m, weights, tr, seed):
    tok = TOK[m]; enc = lambda b: tok(b, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(m).cuda(); net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-5, weight_decay=0.01); sc = torch.amp.GradScaler("cuda")
    w = torch.tensor(len(tr) / (len(L) * np.bincount(t[tr], minlength=len(L))), dtype=torch.float32).cuda() if weights else None
    lf = torch.nn.CrossEntropyLoss(weight=w)
    for _ in range(EPOCHS):
        o = rng.permutation(tr)
        for i in range(0, len(o), 4):
            b = o[i:i + 4]; opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16): l = lf(net(enc([x[j] for j in b])).float(), torch.tensor(t[b]).cuda())
            sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
    net.eval()
    def proba(texts):
        o = np.argsort([len(s) for s in texts]); z = np.zeros((len(texts), len(L)))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(o), 32): z[o[i:i + 32]] = net(enc([texts[j] for j in o[i:i + 32]])).float().softmax(1).cpu().numpy()
        return z
    return proba

def explain(proba, x, te, rep, k):
    from lime.lime_text import LimeTextExplainer
    ex = LimeTextExplainer(class_names=list(L), bow=False, feature_selection="none", random_state=0)
    for i in te[:2] if CHECK else te:
        e = ex.explain_instance(x[i], lambda q: proba(list(q)), labels=[int(t[i])], num_features=10000, num_samples=200 if CHECK else 1000)
        a, b = len(f"caption: {cap[i]} "), len(cs[i]); rows = []
        for f, w in e.as_map()[int(t[i])]:
            p = int(np.atleast_1d(e.domain_mapper.indexed_string.string_position(f))[0])
            rows.append([e.domain_mapper.indexed_string.word(f), "caption" if p < a else "statement" if p < b else "description", round(float(w), 5)])
        if CHECK: print(y[i], sorted(rows, key=lambda q: -abs(q[2]))[:6]); continue
        with LIME.open("a", encoding="utf8") as f: f.write(json.dumps(dict(rep=rep, fold=k, record=int(i), label=y[i], pred=L[e.predict_proba.argmax()], r2=float(e.score if np.isscalar(e.score) else list(e.score.values())[0]), weights=rows)) + "\n")

done = {(d["config"], d["rep"], d["fold"]) for d in map(json.loads, OUT.read_text(encoding="utf8").splitlines())} if OUT.exists() else set()
for name in A[2:] or CONF:
    x, m, w = CONF[name]
    if x is None: print("no descriptions for", name); continue
    for rep in range(int(A[0]), int(A[1]) + 1):
        for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g)):
            if (name, rep, k) in done: continue
            t0 = time.time(); proba = train(x, m, w, tr, 1000 * rep + k); q = proba([x[i] for i in te])
            d = dict(config=name, rep=rep, fold=k, test=te.tolist(), pred=L[q.argmax(1)].tolist(), prob=q.round(4).tolist())
            if name == "full":
                d["probes"] = {n: L[proba([v[i] for i in te]).argmax(1)].tolist() for n, v in PROBES.items()}
                if rep == 0: explain(proba, x, te, rep, k)
            print(name, rep, k, f"acc {np.mean(q.argmax(1) == t[te]):.3f}", {n: round(float(np.mean(np.array(v) == y[te])), 2) for n, v in d.get("probes", {}).items()}, f"{time.time() - t0:.0f}s", flush=True)
            if CHECK: sys.exit()
            with OUT.open("a", encoding="utf8") as f: f.write(json.dumps(d) + "\n")
