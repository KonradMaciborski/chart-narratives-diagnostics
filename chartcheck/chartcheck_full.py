"""ChartCheck with the derendered chart: does the table add anything to the claim when the classifier is the same?

Step "tables": DePlot (google/deplot, greedy, at most 512 new tokens) turns all ChartCheck charts into tables (resumable).
Step "train": one encoder, three inputs (claim; caption+claim; caption+claim+table), official train/t1/t2 splits, predictions stored.
BERT-base uses the settings of chartcheck_inputs.py; DeBERTa-v3-base (--deberta) the same settings without fp16 gradients scaling issues
(bf16 autocast) and frozen word embeddings, which do not fit with their optimizer state in a 4 GB GPU.
Nothing is tuned; the validation set is not used.
Usage: python chartcheck_full.py images | tables | train [--deberta] [seeds]
"""
import hashlib, io, json, os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
C = DATA / "chartcheck"; IMG = C / "images"; IMG.mkdir(exist_ok=True)
TAB, OUT = C / "deplot_tables.json", RESULTS / "chartcheck_full_runs.jsonl"
def load(f):
    D = json.loads((C / f).read_text(encoding="utf8"))
    return dict(claim=[str(d["claim"]) for d in D], caption=[str(d["caption"]) for d in D], g=[d["chart_img"] for d in D],
                y=np.array([str(d["label"]).upper() == "TRUE" for d in D]).astype(int))
S = dict(train=load("train.json"), t1=load("test.json"), t2=load("test_two.json"))
urls = sorted({u for s in S.values() for u in s["g"]}); path = lambda u: IMG / (hashlib.md5(u.encode()).hexdigest() + ".bin")
step = sys.argv[1]
dev = "cpu" if "--cpu" in sys.argv else "cuda"

def png_without_bad_chunks(b):
    import struct, zlib
    if b[:8] != b"\x89PNG\r\n\x1a\n": return b
    out, i = [b[:8]], 8
    while i + 12 <= len(b):
        n, t = struct.unpack(">I4s", b[i:i + 8]); c = b[i:i + 12 + n]
        ok = zlib.crc32(c[4:8 + n]) & 0xffffffff == struct.unpack(">I", c[8 + n:12 + n])[0]
        if ok or t[:1].isupper(): out.append(c)  # keep critical chunks; drop only ancillary ones with a bad CRC
        i += 12 + n
    return b"".join(out)

if step == "images":
    def get(u):
        for k in range(4):
            try:
                if not path(u).exists(): path(u).write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read())
                return None
            except Exception as e: err = str(e); time.sleep(2 * k + 1)
        return u, err
    with ThreadPoolExecutor(4) as ex: bad = [b for b in ex.map(get, urls) if b]
    print(len(urls), "charts; failed:", len(bad), bad[:5])

if step == "tables":
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Pix2StructForConditionalGeneration
    Image.MAX_IMAGE_PIXELS = None
    T = json.loads(TAB.read_text(encoding="utf8")) if TAB.exists() else {}; M = "google/deplot"; n = 0
    proc = AutoProcessor.from_pretrained(M); net = Pix2StructForConditionalGeneration.from_pretrained(M).to(dev).eval()
    for i, u in enumerate(urls):
        if u in T: continue
        t0 = time.time()
        try: im = Image.open(io.BytesIO(path(u).read_bytes())).convert("RGB")
        except Exception:  # 2 charts have an iCCP chunk with a bad CRC; drop ancillary chunks that fail the CRC
            try: im = Image.open(io.BytesIO(png_without_bad_chunks(path(u).read_bytes()))).convert("RGB")
            except Exception as e: print("no image", u[-60:].encode("ascii", "replace"), str(e)[:80], flush=True); continue
        im.thumbnail((3000, 3000))
        with torch.no_grad(): o = net.generate(**proc(images=im, text="Generate underlying data table of the figure below:", return_tensors="pt").to(dev), max_new_tokens=512)
        T[u] = proc.tokenizer.decode(o[0], skip_special_tokens=True); n += 1
        if n % 10 == 0 or i == len(urls) - 1:
            TAB.write_text(json.dumps(T, ensure_ascii=False), encoding="utf8"); print(len(T), "/", len(urls), o.shape[1], f"{time.time() - t0:.1f}s", flush=True)
    TAB.write_text(json.dumps(T, ensure_ascii=False), encoding="utf8"); print("tables", len(T), "missing", len(urls) - len(T))

if step == "train":
    import torch
    from transformers import AutoModel, AutoTokenizer
    deb = "--deberta" in sys.argv; part = int(os.environ.get("CC_PART", 2 if deb else 4))  # DeBERTa-v3 (128k vocabulary) needs parts of 2 in 4 GB
    seeds = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 3
    M, name = ("microsoft/deberta-v3-base", "DeBERTa-v3") if deb else ("bert-base-uncased", "BERT")
    T = json.loads(TAB.read_text(encoding="utf8")); tok = AutoTokenizer.from_pretrained(M)
    tab = lambda s: [T.get(u, "").replace("<0x0A>", " ; ").replace("\n", " ; ") for u in s["g"]]
    X = {"claim": lambda s: [f"claim: {c}" for c in s["claim"]], "caption+claim": lambda s: [f"claim: {c} caption: {a}" for a, c in zip(s["caption"], s["claim"])],
         "caption+claim+table": lambda s: [f"claim: {c} caption: {a} table: {b}" for a, c, b in zip(s["caption"], s["claim"], tab(s))]}
    enc = lambda b: tok(b, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda"); dt = torch.bfloat16 if deb else torch.float16
    done = {(d["model"], d["seed"], d["input"]) for d in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    for seed in range(seeds):
        for inp, fn in X.items():
            if (name, seed, inp) in done: continue
            t0 = time.time(); torch.manual_seed(seed); rng = np.random.default_rng(seed); x, ty = fn(S["train"]), S["train"]["y"]
            net = torch.nn.ModuleDict(dict(b=AutoModel.from_pretrained(M, dtype=torch.float32), h=torch.nn.Linear(768, 2))).cuda(); drop = torch.nn.Dropout(0.1)
            if deb: net["b"].embeddings.word_embeddings.weight.requires_grad_(False)  # frozen word embeddings (128k x 768): fits in 4 GB
            opt = torch.optim.AdamW([q for q in net.parameters() if q.requires_grad], lr=2e-5, weight_decay=0.01); sc = torch.amp.GradScaler("cuda", enabled=not deb); net.train(); ls = []
            for _ in range(3):
                o = rng.permutation(len(x)); tot = 0
                for i in range(0, len(o), 16):
                    b = o[i:i + 16]; b = b[np.argsort([len(x[j]) for j in b])]; opt.zero_grad()
                    for q in range(0, len(b), part):  # parts of the batch of 16: same gradient, fits in 4 GB
                        with torch.autocast("cuda", dtype=dt): z = net["h"](drop(net["b"](**enc([x[j] for j in b[q:q + part]])).last_hidden_state[:, 0]))
                        l = torch.nn.functional.cross_entropy(z.float(), torch.tensor(ty[b[q:q + part]]).cuda(), reduction="sum") / len(b)
                        tot += l.item() * len(b); sc.scale(l).backward()
                    sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update()
                    if "--check" in sys.argv and i > 160: print("check ok", tot / (i + 16), f"{time.time() - t0:.0f}s"); sys.exit()
                ls.append(round(tot / len(x), 4))
            net.eval(); pr = {}
            with torch.no_grad(), torch.autocast("cuda", dtype=dt):
                for s in ("t1", "t2"):
                    v = fn(S[s]); pr[s] = [int(p) for i in range(0, len(v), 16) for p in net["h"](net["b"](**enc(v[i:i + 16])).last_hidden_state[:, 0]).argmax(1).tolist()]
            with OUT.open("a") as f: f.write(json.dumps(dict(model=name, seed=seed, input=inp, train_loss=ls, pred=pr)) + "\n")
            print(name, seed, inp, ls, {s: round(float(np.mean(np.array(pr[s]) == S[s]["y"])), 4) for s in pr}, f"{time.time() - t0:.0f}s", flush=True)
