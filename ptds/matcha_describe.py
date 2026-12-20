"""MatCha descriptions of the PTDS charts, one set per prompt (149 charts, 4 prompts), saved to data/matcha_descriptions.json.

Model and settings as in the original code (Charts-Two-Stream, matcha/matcha_crossval.py): google/matcha-chart2text-pew,
4 beams, at most 512 new tokens. The cache key includes the prompt, so every prompt gets its own descriptions.
Resumable. Requires the images downloaded by two_stream_cv.py. Usage: python matcha_describe.py [number of prompts]
"""
import hashlib, io, json, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Pix2StructForConditionalGeneration
ROOT = Path(__file__).resolve().parents[1]; DATA, RESULTS = ROOT / "data", ROOT / "results"
OUT = DATA / "matcha_descriptions.json"; M = "google/matcha-chart2text-pew"
PROMPTS = ["Generate underlying data table of the figure below:", "What data does this chart show?",
           "Summarize the chart data in a table format:", "Extract the chart data:"][: int(sys.argv[1]) if len(sys.argv) > 1 else 4]
urls = sorted({r["chart_img"] for r in json.loads((DATA / "ptds_text.json").read_text(encoding="utf8"))})
D = json.loads(OUT.read_text(encoding="utf8")) if OUT.exists() else {}
proc = AutoProcessor.from_pretrained(M); net = Pix2StructForConditionalGeneration.from_pretrained(M).to("cuda").eval()
for p in PROMPTS:
    d = D.setdefault(p, {})
    for i, u in enumerate(urls):
        if u in d: continue
        t0 = time.time(); im = Image.open(io.BytesIO((DATA / "ptds_images" / (hashlib.md5(u.encode()).hexdigest() + ".bin")).read_bytes())).convert("RGB")
        with torch.no_grad(): o = net.generate(**proc(images=im, text=p, return_tensors="pt").to("cuda"), max_new_tokens=512, num_beams=4, early_stopping=True)
        d[u] = proc.tokenizer.decode(o[0], skip_special_tokens=True); OUT.write_text(json.dumps(D, indent=1, ensure_ascii=False), encoding="utf8")
        print(PROMPTS.index(p), i, o.shape[1], f"{time.time() - t0:.1f}s", d[u][:90].encode("ascii", "replace").decode(), flush=True)
