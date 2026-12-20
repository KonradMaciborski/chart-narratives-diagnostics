"""Rescoring of the "shuffled" LLM condition of the earlier study (Discussion of the paper).

In that condition the statements were moved to other charts, but each record kept the label of its chart. A model that
recognizes the statement correctly is then usually counted as wrong. This script scores the published predictions
against the class of the statement instead.

Input: the archive "LLM tests.zip" of the earlier study (OSF project 6g2ea, https://osf.io/6g2ea/). Run the script inside
its LlmTests folder, which holds PTDS.json and outputs/. Usage: python rescore.py
"""
import collections, json
from sklearn.metrics import accuracy_score, f1_score

MODELS = ["gpt-5.4", "gpt-5.4-mini", "claude-3-5-sonnet", "llama-3.3-70b"]
L = ["inference", "sensationalism", "oversimplification", "neutral"]
F1 = lambda a, b: f1_score(a, b, labels=L, average="macro", zero_division=0)
load = lambda f: json.load(open(f, encoding="utf8"))

cls = collections.defaultdict(set)  # class of each statement in PTDS
for r in load("PTDS.json"): cls[r["story"]].add(r["manip_class"].lower())
print("statements with more than one class:", sum(len(v) > 1 for v in cls.values()), "| distinct statements:", len(cls))
of = lambda s: next(iter(cls[s])) if s in cls else None

for m in MODELS:
    for c in ["text_only", "text_and_image", "text_and_image_shuffled"]:
        d = load(f"outputs/{m}_{c}.json"); p = [r["final_verdict"] for r in d]; y = [r["original_class"] for r in d]
        z = [of(r["statement"]) for r in d]; miss = sum(x is None for x in z)
        line = f"{m} {c} | label in file: acc {accuracy_score(y, p):.3f} F1 {F1(y, p):.3f}"
        line += f" | class of statement: acc {accuracy_score(z, p):.3f} F1 {F1(z, p):.3f}" if not miss else f" | {miss} statements not found"
        print(line)
        if c.endswith("shuffled"):
            print("    label in file equals class of statement:", sum(a == b for a, b in zip(y, z)),
                  "| counted as errors:", sum(a != b for a, b in zip(y, p)),
                  "| of these, prediction equals class of statement:", sum(a != b and b == q for a, b, q in zip(y, p, z)))

print("=====")
for m in MODELS:
    d = load(f"outputs/{m}_text_and_image_shuffled.json"); y = [r["original_class"] for r in d]
    z = [of(r["statement"]) for r in d]; p = [r["final_verdict"] for r in d]
    print(m, "perfect statement classifier scored as in the earlier study: acc %.3f F1 %.3f" % (accuracy_score(y, z), F1(y, z)))
    e = load(f"outputs/{m}_text_and_image.json")
    for c in L:
        print(f"    {c:20s} recall, matching pairs {sum(r['original_class'] == c == r['final_verdict'] for r in e) / y.count(c):.2f}"
              f" | shuffled, by class of statement {sum(a == c == b for a, b in zip(z, p)) / z.count(c):.2f}",
              collections.Counter(b for a, b in zip(z, p) if a == c).most_common(3))
