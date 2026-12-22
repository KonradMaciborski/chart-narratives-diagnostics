# What Do Classifiers of Manipulative Chart Narratives Learn?

Code, generated chart descriptions and stored predictions for the paper
"What Do Classifiers of Manipulative Chart Narratives Learn? Investigating Linguistic Shortcuts in Multimodal Classification".

The PTDS diagnostics below run on the bundled data and stored predictions without a GPU.
ChartCheck and the earlier LLM experiments require additional files listed under Data.
The training scripts regenerate `results/` from scratch.

## Layout

| Folder | Contents |
|---|---|
| `data/` | `ptds_text.json`: text fields of PTDS (300 records); `matcha_descriptions.json`: MatCha descriptions of the 149 PTDS charts, one set per prompt |
| `ptds/` | Experiments on PTDS (Sections 4 and 5 of the paper) |
| `chartcheck/` | Experiments on ChartCheck (Section 5.9) |
| `llm_rescoring/` | Rescoring of the shuffled LLM condition of the earlier study (Section 6.1) |
| `results/` | Predictions for every fold and the summaries computed from them |

## Scripts and the paper

| Paper | Training script (GPU) | Summary (CPU) | Output |
|---|---|---|---|
| Table 2, ablations and inputs | `ptds/ablations_cv.py 0 4` | `ptds/ablations_summary.py` | `ablations_results.json` ("configs") |
| Table 2, BERT on the statement and on caption + statement | `ptds/bert_inputs.py 10` | `ptds/bert_inputs_summary.py` | `bert_inputs_results.json` |
| Table 3, two-stream ViT+BERT | `ptds/two_stream_cv.py 10` | `ptds/two_stream_summary.py` | `two_stream_results.json` |
| Table 4, shallow text baselines | `ptds/text_baselines.py` (CPU) | | `text_baselines_results.json` |
| Table 5, the three deceptive classes | `ptds/same_source.py` (CPU), `ptds/same_source.py bert` | | `same_source_results.json` |
| Table 6, input probes | `ptds/ablations_cv.py` ("full") | `ptds/ablations_summary.py` | `ablations_results.json` ("probes") |
| Table 7, attributions on unseen records (LIME) | `ptds/ablations_cv.py` (repeat 0) | `ptds/ablations_summary.py` | `ablations_results.json` ("lime", "lime_top") |
| Section 5.2, degenerate MatCha descriptions | | `ptds/description_quality.py` | printed |
| Section 5.8, errors on unseen records | | `ptds/errors_summary.py` | printed |
| Table 8, ChartCheck, linear models and BERT | `chartcheck/chartcheck_inputs.py`, `chartcheck/chartcheck_inputs.py bert` | | `chartcheck_results.json` |
| Table 8, ChartCheck with DePlot tables | `chartcheck/chartcheck_full.py images`, `tables`, `train 3`, `train --deberta 3` | `chartcheck/chartcheck_full_summary.py`, `chartcheck/chartcheck_full_diff.py` | printed |
| Section 6.1, shuffled LLM condition | | `llm_rescoring/rescore.py` | printed |

The MatCha descriptions are produced by `ptds/matcha_describe.py`, which needs the chart images; `ptds/two_stream_cv.py`
downloads them to `data/ptds_images/` from the URLs in `ptds_text.json`.
All training scripts append one line per fold and resume where they stopped. Each script states its settings in its docstring.

## Additional PTDS diagnostics (CPU)

Run from the repository root with Python 3.11. Each script prints JSON to standard
output. The commands below regenerate the four bundled summaries. Omit the
redirection to inspect the numbers without updating files.

```bash
python ptds/dataset_diagnostics.py > results/dataset_diagnostics.json
python ptds/probe_transitions.py > results/probe_transitions.json
python ptds/lime_diagnostics.py > results/lime_diagnostics.json
python ptds/truncation_analysis.py > results/truncation_analysis.json
```

The first three scripts use the Python standard library. The truncation audit
uses `tokenizers==0.23.3` and `huggingface_hub` (both installed with the full
requirements). For a minimal environment, run
`python -m pip install tokenizers==0.23.3 huggingface_hub`.
The audit loads only `tokenizer.json` from `bert-base-uncased` at revision
`86b5e0934494bd15c9632b12f734a8a67f723594`. It uses the Hugging Face cache
or downloads the file on first use. To run offline with a local copy, use
`python ptds/truncation_analysis.py --tokenizer /path/to/tokenizer.json`.
Record IDs are zero-based positions in `data/ptds_text.json`.

| Script | Inputs and interpretation | Expected result |
|---|---|---|
| `dataset_diagnostics.py` | Section 3.2. Groups records by chart URL, counts whitespace-separated words and checks bracketed numeric markers in the statement. Caption comparisons use raw strings. | 300 records, 149 charts, 146 shared by neutral and deceptive statements. Mean lengths 13.6 and 19.3 words, respectively. |
| `probe_transitions.py` | Section 5.6 and Figure 3. Uses full-model folds in `ablations_folds.jsonl`. Matrix rows are original predictions and columns are predictions after insertion, both in `class_order`. | 596 changes among 1,500 pairs with six cue words. Of these changes, 554 (93.0%) lead to Sensationalism. Six neutral words change 6 predictions. |
| `lime_diagnostics.py` | Sections 4.6 and 5.7. Reads `lime_heldout.jsonl`. Divides each field's mean share of absolute weight by its mean occurrence count. Reports local surrogate fit separately. | Median R² 0.685 overall and 0.593 for Neutral. The normalized statement weight is about 2.8 times that of either other field. |
| `truncation_analysis.py` | Sections 5.6, 5.8 and 6.4. Rebuilds the full input with the original MatCha prompt from `matcha_descriptions.json`, including BERT special tokens. Joins visibility to the same full-model folds. | 37 inputs exceed 512 tokens. Six captions exhaust the input. Among 294 visible records the change rates are 40.6% and 0.4%. Of 16 Sensationalism-to-Neutral errors, 15 occur on three records with hidden statements. |

Change rates are unweighted means of the 25 fold rates. Transition counts pool
five held-out predictions per record. The truncation audit bounds the length
of every insertion using the longest tokenized word in the two probe lists
and the maximum insertion length (24 words). It stops if this bound cannot
establish visibility for a record whose caption leaves room in the input.

## Data

- **PTDS** (PlotTwist DataSet, MIT license): https://huggingface.co/datasets/WieszczUrsynowa/PTDS-PlotTwistDataSet.
  `data/ptds_text.json` holds its text fields (`chart_img`, `caption`, `manip_class`, `story`, `statement_reframed`).
- **ChartCheck** is not included, because its repository states no license. Download `train.json`, `validation.json`,
  `test.json` and `test_two.json` from `data/ChartCheck_final` of https://github.com/mubasharaak/ChartCheck into
  `data/chartcheck/`. `chartcheck/chartcheck_full.py images` downloads the chart images and `tables` creates the DePlot tables.
- **LLM outputs of the earlier study**: archive "LLM tests.zip" in OSF project 6g2ea (https://osf.io/6g2ea/).
  Run `llm_rescoring/rescore.py` inside its `LlmTests` folder.

## Environment

Python 3.11.9 with the packages in `requirements.txt` (PyTorch with CUDA 12.6). All GPU experiments ran on one GPU with 4 GB
of memory. Pretrained models are downloaded from Hugging Face: `bert-base-uncased`, `FacebookAI/roberta-base`,
`microsoft/deberta-v3-base`, `google/vit-base-patch16-224-in21k`, `google/matcha-chart2text-pew`, `google/deplot`.

Run the scripts from the repository root, for example `python ptds/ablations_summary.py`.
