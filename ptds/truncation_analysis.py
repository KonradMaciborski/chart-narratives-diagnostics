"""Audit the 512-token BERT input and its impact on Sections 5.6 and 5.8."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tokenizers import Tokenizer
from probe_transitions import ROOT, full_folds, transitions

REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
PROMPT = "Generate underlying data table of the figure below:"
LIMIT = 512
# Both insertion vocabularies in ablations_cv.py. Check the worst case, including repeats.
WORDS = (
    "alarming catastrophic proves certainly hoax fraud panic collapse guaranteed always "
    "never explosive crisis devastating manipulated monthly regional printed coloured "
    "listed upper lower left right average annual blue green wide narrow"
).split()


def audit(tokenizer, records, descriptions, folds):
    tokenizer.no_padding()
    tokenizer.no_truncation()
    # BERT splits whitespace-separated words independently. Bound the token cost
    # of any 3/6/12/24-word draw without replaying the training script's RNG.
    max_pieces = max(len(tokenizer.encode(w, add_special_tokens=False).ids) for w in WORDS)
    truncated, hidden, visible = [], set(), set()
    for i, r in enumerate(records):
        caption = f"caption: {r['caption'] or ''}"
        prefix = f"{caption} story: {r['story'] or ''} description: "
        text = prefix + descriptions[r["chart_img"]]
        # All three lengths include [CLS] and [SEP].
        if len(tokenizer.encode(text).ids) > LIMIT:
            truncated.append(i)
        if len(tokenizer.encode(caption).ids) >= LIMIT:
            hidden.add(i)
        elif len(tokenizer.encode(prefix).ids) + 24 * max_pieces <= LIMIT:
            visible.add(i)
        else:
            raise ValueError(f"Record {i} needs exact probe tokenization near the cutoff")

    errors = Counter()
    for d in folds:
        for i, pred in zip(d["test"], d["pred"], strict=True):
            if records[i]["manip_class"] == "Sensationalism" and pred == "Neutral":
                errors[i] += 1
    probes = {}
    for name in ("6 cue words", "6 neutral words"):
        stats = transitions(folds, name, visible)
        probes[name] = {k: stats[k] for k in ("pairs", "changed", "mean_fold_change_pct")}
    return {
        "token_limit": LIMIT,
        "records": len(records),
        "truncated_full_inputs": len(truncated),
        "truncated_record_ids": truncated,
        "caption_exhausts_input_ids": sorted(hidden),
        "records_retaining_all_inserted_words": len(visible),
        "visible_only": probes,
        "sensationalism_as_neutral": {
            "total": errors.total(),
            "caption_exhausts_input": sum(errors[i] for i in hidden),
            "by_record": dict(sorted(errors.items())),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="Local bert-base-uncased tokenizer.json")
    path = parser.parse_args().tokenizer
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("bert-base-uncased", "tokenizer.json", revision=REVISION)
    records = json.loads((ROOT / "data/ptds_text.json").read_text(encoding="utf8"))
    descriptions = json.loads((ROOT / "data/matcha_descriptions.json").read_text(encoding="utf8"))
    result = audit(Tokenizer.from_file(str(path)), records, descriptions[PROMPT], full_folds(len(records)))
    print(json.dumps(result, indent=2))
