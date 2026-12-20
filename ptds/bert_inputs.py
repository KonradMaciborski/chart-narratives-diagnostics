"""BERT on PTDS: statement alone vs caption + statement, on the same folds.

Re-implementation of the published classifier from its reported settings (Applied Sciences 2026, 16(9), 4573):
BERT-base uncased, linear head on [CLS], at most 512 tokens, AdamW 2e-5, weight decay 0.01, gradient clipping 1.0,
8 epochs, batch size 4, inverse-frequency class weights, mixed precision. The last epoch is evaluated; nothing is tuned.

Two kinds of 5-fold split: "grouped" (all records of a chart in one fold, same splits as text_baselines.py)
and "ungrouped" (stratified by class only). Both inputs use identical folds and seeds, so results are paired.
Each fold is appended to bert_inputs_folds.jsonl; an interrupted run resumes where it stopped.
Usage: python bert_inputs.py [repeats]
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from transformers import AutoTokenizer, BertModel

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
OUT = RESULTS / "bert_inputs_folds.jsonl"
REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
MODEL, EPOCHS, BATCH, LR = "bert-base-uncased", 8, 4, 2e-5
R = json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))
y = np.array([r["manip_class"] for r in R]); classes = np.unique(y)
t = np.searchsorted(classes, y)
g = np.array([r["chart_img"] for r in R])
INPUTS = {"statement": [f"story: {r['story'] or ''}" for r in R],
          "caption+statement": [f"caption: {r['caption'] or ''} story: {r['story'] or ''}" for r in R]}
tok = AutoTokenizer.from_pretrained(MODEL)

class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = BertModel.from_pretrained(MODEL)
        self.drop = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.bert.config.hidden_size, len(classes))
    def forward(self, b):
        return self.head(self.drop(self.bert(**b).last_hidden_state[:, 0]))

def enc(texts):
    return tok(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")

def fold(texts, tr, te, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    n = np.bincount(t[tr], minlength=len(classes))
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(tr) / (len(classes) * n), dtype=torch.float32).cuda())
    scaler = torch.amp.GradScaler("cuda")
    net.train()
    for _ in range(EPOCHS):
        o = rng.permutation(tr)
        for i in range(0, len(o), BATCH):
            b = o[i:i + BATCH]; opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(enc([texts[j] for j in b])).float(), torch.tensor(t[b]).cuda())
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update()
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        return np.concatenate([net(enc([texts[j] for j in te[i:i + 32]])).argmax(1).cpu().numpy() for i in range(0, len(te), 32)])

done = set()
if OUT.exists():
    done = {(d["split"], d["rep"], d["fold"], d["input"]) for d in map(json.loads, OUT.read_text(encoding="utf8").splitlines())}
for rep in range(REPEATS):
    for split, S in (("grouped", StratifiedGroupKFold), ("ungrouped", StratifiedKFold)):
        for k, (tr, te) in enumerate(S(n_splits=5, shuffle=True, random_state=rep).split(y, y, g if split == "grouped" else None)):
            for name, texts in INPUTS.items():
                if (split, rep, k, name) in done: continue
                t0 = time.time(); p = fold(texts, tr, te, 1000 * rep + k)
                with OUT.open("a", encoding="utf8") as f:
                    f.write(json.dumps(dict(split=split, rep=rep, fold=k, input=name, test=te.tolist(), pred=classes[p].tolist(), sec=round(time.time() - t0, 1))) + "\n")
                print(split, rep, k, name, f"acc {np.mean(p == t[te]):.3f}  {time.time() - t0:.0f}s", flush=True)
