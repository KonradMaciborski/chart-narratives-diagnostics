# What Do Classifiers of Manipulative Chart Narratives Learn?

Code, generated chart descriptions and stored predictions for the paper
"What Do Classifiers of Manipulative Chart Narratives Learn? A Diagnostic Study of Chart-to-Text Derendering".

Every number in the paper can be recomputed from `results/` with the summary scripts, without a GPU.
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
