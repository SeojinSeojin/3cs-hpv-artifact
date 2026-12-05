# HPV vaccine hesitancy on Reddit: WHO 3Cs with open-weight LLMs

The pipeline classifies Reddit
posts and comments about HPV and the HPV vaccine on two dimensions of the WHO 3Cs model of
vaccine hesitancy (Confidence and Complacency). It uses four open-weight large language
models and then compares how common each dimension was before, during and after COVID-19.

## Requirements

- Linux with an NVIDIA GPU (24 GB of VRAM is enough for all four models) for steps 1–4
- Python 3.12
- Any machine, CPU only, for step 5 (the analyses and figures)

Models are downloaded from the Hugging Face Hub on first use:
`microsoft/Phi-4-mini-instruct`, `google/gemma-4-E4B-it`, `Qwen/Qwen3.5-9B` and
`openai/gpt-oss-20b`.

## Data

The text of the Reddit posts and comments and the Reddit IDs are not distributed, in line with the
study's IRB protocol and Reddit's Data API Terms. [data/release/](data/release/) holds the
de-identified data the analyses need, with pseudonymous IDs: the subreddit, month, period and
relevance decision of all 10,195 collected entries; the human labels for the relevance validation
set, the labelled set and the test set; and each model's scores and classifications for the final
corpus. See [data/release/README.md](data/release/README.md).

The collection script is in [code/0_collect/](code/0_collect/) for transparency. A new run of it
will not give the same corpus, because Reddit content and its API change over time.

## Setup

```bash
./setup.sh        # creates .venv-llm with the pinned versions in requirements-llm.lock.txt
source env.sh     # makes the shared modules in code/common importable
```

`requirements.txt` lists the same dependencies with looser versions for other environments.

## Reproducing the results

```bash
./run_all.sh          # full pipeline, steps 1–5
./run_all.sh 5        # analyses and figures only (CPU)
./run_all.sh 3 4      # any subset of steps
```

| step | description | GPU |
|---|---|---|
| 1 | Evaluate the relevance filter on the validation set | yes |
| 2 | Build the final corpus (study period and relevance filter) | yes |
| 3 | Evaluate the 3Cs classifier on the labelled set and the held-out test set | yes |
| 4 | Score the final corpus with each model | yes |
| 5 | Period rates, standardization, time series, community and reply analyses, agreement among models, threshold sensitivity, figures | no |

The full pipeline needs the collected text in `data/raw/` and `data/labels/` (layout in
[data/README.md](data/README.md)). Outputs are written to `results/`. Step 5 can also be run in Google Colab with
[notebooks/step5_analysis.ipynb](notebooks/step5_analysis.ipynb), given the outputs of
steps 2 and 4.

### From the public release only (CPU)

The analyses that depend only on model scores and labels can be reproduced from `data/release/`
(results that use random draws can differ in the last digit; see its README):

```bash
source env.sh
E=data/release/model_scores.csv
python code/5_analysis/rates_by_model.py   --entries $E                 # S2 Table
python code/5_analysis/model_agreement.py  --entries $E                 # Table 5, S6 Table
python code/5_analysis/coder_thresholds.py --entries $E \
       --thresholds data/release/thresholds.csv --coders data/release/labels_test_set.csv   # Table 6, S5 Table
python code/5_analysis/analysis_mix.py     --entries data/release/model_scores_ensemble.csv  # period rates, standardization
```

The other step-5 analyses (`analysis_groups.py`, `analysis_ts.py`, `analysis_threads.py`,
`analysis_threadnull.py`, `make_figures.py`) take the same `--entries` file.
`analysis_thread_overlap.py` needs the text.

Model outputs can differ slightly across GPU types and library versions. Use the pinned
environment from `setup.sh` for the closest match.

## Repository layout

```
code/0_collect/      Reddit data collection (for the record)
code/common/         shared modules: model loading, prompts, scoring
code/1_relevance/    relevance filter
code/2_corpus/       final corpus construction
code/3_classifier/   classifier evaluation on the labelled set
code/4_scoring/      corpus scoring and prevalence
code/5_analysis/     statistical analyses and figures
code/tools/          annotation and inter-annotator agreement helpers
notebooks/           Colab version of step 5
archive/             earlier launcher, including the chain-of-thought arm
data/                data layout (contents not distributed)
```

## License

Released under the [MIT License](LICENSE). The license covers the code only. It does not
cover the Reddit data or the language models, which keep their own terms.
