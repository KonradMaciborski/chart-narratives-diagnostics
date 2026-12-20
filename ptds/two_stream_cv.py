"""Two-stream ViT+BERT on PTDS: both streams, text only, image only, with equal settings and common folds.

Architecture and training follow the original code (github.com/KStruniawski/Charts-Two-Stream, main script): ViT-base
(in21k) and BERT-base, one pooled vector per stream, cross-attention fusion, encoders frozen except for the top two layers,
which are trained from epoch 6; AdamW, weight decay 0.01, clipping 1.0, batch 16, 100 epochs, learning rate 2e-4 with warm-up
(100 steps) while frozen and 2e-5 afterwards, inverse-frequency class weights, last epoch evaluated.
Differences, on purpose: (1) all three variants share the same settings; (2) 5-fold CV with all records of a chart in one fold,
the same folds as bert_inputs.py "grouped"; (3) text is cut at 512 tokens, not 512 characters; (4) a missing image is an error,
not a blank picture; (5) outputs of the frozen lower layers are computed once, without dropout; (6) no validation split.
Results are appended to two_stream_folds.jsonl; an interrupted run resumes. Usage: python two_stream_cv.py [repeats] [check]
"""
import hashlib, io, json, sys, time, urllib.request
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from transformers import AutoTokenizer, BertModel, ViTImageProcessor, ViTModel

ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
OUT = RESULTS / "two_stream_folds.jsonl"; IMG = DATA / "ptds_images"; IMG.mkdir(exist_ok=True)
CHECK = "check" in sys.argv; REPEATS = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
DEV = "cpu" if CHECK else "cuda"; EPOCHS = 7 if CHECK else 100
R = json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))
y = np.array([r["manip_class"] for r in R]); L = np.unique(y); t = np.searchsorted(L, y); g = np.array([r["chart_img"] for r in R])
VIT, BERT = "google/vit-base-patch16-224-in21k", "bert-base-uncased"

def image(u):
    f = IMG / (hashlib.md5(u.encode()).hexdigest() + ".bin")
    if not f.exists():
        f.write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read())
    return Image.open(io.BytesIO(f.read_bytes())).convert("RGB")
charts = sorted(set(g)); pics = [image(u) for u in charts]; ci = np.array([charts.index(u) for u in g]); print("charts", len(pics), flush=True)

first = lambda o: o[0] if isinstance(o, tuple) else o
def amask(m):  # additive attention mask for the BERT layers
    return (1.0 - m[:, None, None, :].float()) * -1e4

# outputs of the ten frozen lower layers
vit, bert = ViTModel.from_pretrained(VIT).to(DEV).eval(), BertModel.from_pretrained(BERT).to(DEV).eval()
tok, proc = AutoTokenizer.from_pretrained(BERT), ViTImageProcessor.from_pretrained(VIT)
vlayers = vit.layers if hasattr(vit, "layers") else vit.encoder.layer
V, T = [], []
with torch.no_grad():
    for i, p in enumerate(pics):
        o = vit(**proc(images=p, return_tensors="pt").to(DEV), output_hidden_states=True); V.append(o.hidden_states[10][0].cpu())
        if i == 0:
            h = o.hidden_states[10]
            for l in vlayers[10:]: h = first(l(h))
            print("ViT split error", (vit.pooler(vit.layernorm(h)) - o.pooler_output).abs().max().item())
    for i, r in enumerate(R):
        e = tok(f"{r['caption'] or ''} {r['story'] or ''}", truncation=True, max_length=512, return_tensors="pt").to(DEV)
        o = bert(**e, output_hidden_states=True); T.append(o.hidden_states[10][0].cpu())
        if i == 0:
            pad = nn.functional.pad(o.hidden_states[10], (0, 0, 0, 7)); m = nn.functional.pad(e["attention_mask"], (0, 7)); h = pad
            for l in bert.encoder.layer[10:]: h = first(l(h, attention_mask=amask(m)))
            print("BERT split error (with padding)", (bert.pooler(h) - o.pooler_output).abs().max().item())
V = torch.stack(V); del vit, bert, vlayers
if DEV == "cuda": torch.cuda.empty_cache()

class Net(nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode = mode; D = 768
        if mode != "text":
            m = ViTModel.from_pretrained(VIT); self.vl = nn.ModuleList((m.layers if hasattr(m, "layers") else m.encoder.layer)[10:])
            self.vn, self.vp, self.vproj = m.layernorm, m.pooler, nn.Linear(D, D)
        if mode != "image":
            m = BertModel.from_pretrained(BERT); self.tl = nn.ModuleList(m.encoder.layer[10:]); self.tp, self.tproj = m.pooler, nn.Linear(D, D)
        if mode == "both":
            self.att = nn.MultiheadAttention(D, 4, batch_first=True); self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.ffn = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Dropout(0.1), nn.Linear(4 * D, D), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(D, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, len(L)))
        self.enc = [p for n in ("vl", "vn", "vp", "tl", "tp") if hasattr(self, n) for p in getattr(self, n).parameters()]
        for p in self.enc: p.requires_grad = False
    def unfreeze(self):
        for n in ("vl", "tl"):
            if hasattr(self, n):
                for p in getattr(self, n).parameters(): p.requires_grad = True
    def forward(self, ix):
        if self.mode != "text":
            h = V[ci[ix]].to(DEV)
            for l in self.vl: h = first(l(h))
            v = self.vproj(self.vp(self.vn(h)))
            if self.mode == "image": return self.head(v)
        s = [T[i] for i in ix]; h = nn.utils.rnn.pad_sequence(s, batch_first=True).to(DEV)
        m = torch.tensor([[j < len(x) for j in range(h.shape[1])] for x in s], device=DEV)
        for l in self.tl: h = first(l(h, attention_mask=amask(m)))
        x = self.tproj(self.tp(h))
        if self.mode == "both":
            a, _ = self.att(x[:, None], v[:, None], v[:, None]); x = self.n1(a[:, 0] + x); x = self.n2(x + self.ffn(x))
        return self.head(x)

def fold(mode, tr, te, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(mode).to(DEV); net.train()
    w = len(tr) / (len(L) * np.bincount(t[tr], minlength=len(L))); lf = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32).to(DEV))
    mk = lambda lr: torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    opt, sc, step, ls = mk(2e-4), torch.amp.GradScaler(DEV, enabled=DEV == "cuda"), 0, []
    for ep in range(EPOCHS):
        if ep == 5: net.unfreeze(); opt = mk(2e-5)
        o = rng.permutation(tr); tot = 0
        for i in range(0, len(o), 16):
            b = o[i:i + 16]
            if ep < 5:
                for q in opt.param_groups: q["lr"] = 2e-4 * min(1, step / 100)
            opt.zero_grad()
            with torch.autocast(DEV, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16, enabled=DEV == "cuda"): z = net(b)
            l = lf(z.float(), torch.tensor(t[b]).to(DEV)); tot += l.item()
            sc.scale(l).backward(); sc.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); step += 1
        ls.append(tot / (len(o) / 16))
    net.eval()
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.float16 if DEV == "cuda" else torch.bfloat16, enabled=DEV == "cuda"):
        return np.concatenate([net(te[i:i + 32]).argmax(1).cpu().numpy() for i in range(0, len(te), 32)]), ls

done = {(d["rep"], d["fold"], d["mode"]) for d in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
for rep in range(REPEATS):
    for k, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(y, y, g)):
        for mode in ("both", "text", "image"):
            if (rep, k, mode) in done: continue
            t0 = time.time(); p, ls = fold(mode, tr, te, 1000 * rep + k)
            print(rep, k, mode, f"acc {np.mean(p == t[te]):.3f} loss {ls[0]:.2f}->{ls[-1]:.3f} {time.time() - t0:.0f}s", flush=True)
            if not CHECK:
                with OUT.open("a") as f: f.write(json.dumps(dict(rep=rep, fold=k, mode=mode, test=te.tolist(), pred=L[p].tolist(), loss=[round(x, 4) for x in ls[::10] + ls[-1:]])) + "\n")
        if CHECK: sys.exit()
