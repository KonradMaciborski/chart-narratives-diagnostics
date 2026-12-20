"""Degenerate MatCha descriptions: the table separator "|" makes up more than half of the non-space characters
(Section 5.2 of the paper). Counted for each of the four prompts over the 149 PTDS charts."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
D = json.loads((DATA / "matcha_descriptions.json").read_text(encoding="utf8"))
for k, (prompt, d) in enumerate(D.items(), 1):
    bad = [u for u, v in d.items() if v.count("|") > 0.5 * len(v.replace(" ", ""))]
    print(f"prompt {k} ({prompt!r}): {len(bad)} of {len(d)} descriptions mostly '|'")
