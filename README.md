# TIME-structured vs zero-shot prompting of multimodal LLMs for non-viable tissue in chronic wound images

Code, prompts, configuration and per-call outputs for:

> Wittayavanichai K, Wittayavanichai K. *Structured TIME-framework prompting does not improve multimodal large language model detection of non-viable tissue in chronic wound photographs: a paired diagnostic accuracy study.* Submitted to Progress in Applied Science and Technology (2026).

Three multimodal LLMs (GPT-6.2-sol, Claude Sonnet 5.5, Gemini 3.8 Flash) were each given 141 LUTSeg images (39 patients) plus 13 WoundTissue images (exploratory), with a zero-shot prompt and a TIME-structured prompt, 3 runs each (2,772 API calls, 4 Dec 2026). The reference standard came from the released tissue masks.

## Data (not included)
The wound images and masks are **not redistributed** here. Download them from the original sources into `data/`:
```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ksanchez84/LUTSeg', repo_type='dataset', local_dir='data/LUTSeg')"   # CC BY 4.0
git clone https://github.com/akabircs/WoundTissue data/WoundTissue                                                                                        # CC BY-NC-SA 4.0
```
`outputs/reference_V2.csv` (tissue percentages derived from the masks) is shared under the licence of the source dataset for each row.

## Environment
Python 3.14, Windows 11 Pro. `pip install -r requirements.txt`

## Files
| File | Purpose |
|---|---|
| `config_V8.yaml` | All settings (datasets, models, thresholds, analysis). Scripts read everything from here. |
| `prompts_V1.md` | Zero-shot and TIME prompts (frozen; SHA in each log row). |
| `build_reference_V2.py` | Masks -> reference labels (`outputs/reference_V2.csv`). |
| `mask_qc_V1.py` | Mask quality check (`outputs/qc_V1/`). |
| `make_heel_review_xlsx_V1.py`, `import_heel_review_V1.py` | Heel / stable eschar review by the PI (`inputs/heel_eschar_review_V2.csv`; no heel images found). |
| `smoke_test_V2.py`, `smoke_one_model_V1.py`, `check_gemini_models_V1.py`, `merge_model_locks_V1.py` | One-call checks per model; writes `outputs/model_lock_V2.yaml`. |
| `run_pilot_V3.py` (imports `run_pilot_V2.py`) | Sends the API calls; logs `outputs/raw_responses_V2.jsonl` and `outputs/parsed_responses_V2.csv`. |
| `analyze_pilot_V4.py` | Statistics -> `outputs/results_V2/<subset>/results_V4.xlsx`. |
| `analyze_gold_V1.py` | Post hoc analysis in the 46-image LUTSeg gold-standard subset. |
| `make_manuscript_tables_V1.py` | Manuscript tables (`outputs/manuscript_tables_20261204_V1.md`). |

## Reproduce
```bash
python build_reference_V2.py --config config_V8.yaml
python smoke_test_V2.py --config config_V8.yaml          # needs API keys
python run_pilot_V3.py --config config_V8.yaml --all     # 2,772 calls; skips calls already logged
python analyze_pilot_V4.py --config config_V8.yaml --subset all
python analyze_gold_V1.py
```
To re-analyse without calling any API, keep the shipped `outputs/` files and run only `analyze_pilot_V4.py`.

API keys are read from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`) or a hidden prompt; they are never written to disk. Model outputs are stochastic (provider-default temperature), so re-running the API calls will not reproduce identical responses.

## Analysis
Primary estimand: paired accuracy difference (TIME minus zero-shot) per model for non-viable tissue present (>=1% of wound area), run 1, with a 95% patient-cluster percentile bootstrap CI (2,000 resamples, seed 20261203). Secondary: mid-p McNemar with Holm correction, Se/Sp/PPV/NPV with Wilson CIs, Fleiss kappa across runs, debridement type weighted kappa.

## Ethics
Secondary analysis of public, de-identified datasets; exemption from the Human Research Ethics Committee of Thammasat University (Medicine).

## Licence
Code: MIT (see `LICENSE`). Datasets: see their own licences.

## Contact
Kanit Wittayavanichai, Faculty of Medicine, Thammasat University (witkanit@tu.ac.th)
