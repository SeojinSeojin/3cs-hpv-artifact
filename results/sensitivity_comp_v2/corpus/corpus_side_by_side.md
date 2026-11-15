# Complacency sensitivity: corpus period rates (main vs revised prompts)

7,145 model-classified entries per model; the 542 gold entries keep their human labels (as in the main analysis). Either = confidence or complacency; confidence predictions are the main analysis's (results/entries_matched.csv) in every column. Models at matched thresholds from the labelled set; ENSEMBLE = at least 2 of 4. Standardized = each period's subreddit rates reweighted to the Pre-COVID subreddit mix of the same model (analysis_mix.standardize). Rates in %, change = Post − Pre in percentage points.

Prompt sha256: `f92b81eeca51a2d4f4ea530b92cd98a17b7652fb731ca797bb0d70ffaebe3a96`

Check: main ENSEMBLE either-rates rebuilt here vs results/analysis_ensemble/mix.txt: 6 values, max |diff| = 0.0 pp

## Complacency

| Model | Method | Crude Pre | Crude COVID | Crude Post | Crude Δ | Std Pre | Std COVID | Std Post | Std Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phi-4-mini-instruct | main (M1_definition) | 9.3 | 8.6 | 6.0 | -3.3 | 9.3 | 10.8 | 7.4 | -1.9 |
| Phi-4-mini-instruct | M1_comp_v2 | 11.8 | 11.3 | 8.1 | -3.6 | 11.8 | 13.7 | 10.7 | -1.0 |
| Phi-4-mini-instruct | M2_comp_v2 | 11.9 | 11.4 | 8.2 | -3.8 | 11.9 | 15.4 | 10.5 | -1.5 |
| gemma-4-E4B-it | main (M1_definition) | 10.9 | 11.8 | 9.2 | -1.7 | 10.9 | 12.3 | 8.3 | -2.6 |
| gemma-4-E4B-it | M1_comp_v2 | 9.3 | 9.2 | 6.6 | -2.7 | 9.3 | 9.3 | 6.0 | -3.3 |
| gemma-4-E4B-it | M2_comp_v2 | 14.2 | 14.2 | 11.0 | -3.2 | 14.2 | 15.7 | 11.9 | -2.4 |
| Qwen3.5-9B | main (M1_definition) | 10.7 | 10.7 | 8.0 | -2.7 | 10.7 | 10.4 | 8.0 | -2.7 |
| Qwen3.5-9B | M1_comp_v2 | 10.6 | 11.6 | 8.8 | -1.8 | 10.6 | 12.8 | 9.9 | -0.7 |
| Qwen3.5-9B | M2_comp_v2 | 13.5 | 13.0 | 9.7 | -3.9 | 13.5 | 13.7 | 11.1 | -2.4 |
| gpt-oss-20b | main (M1_definition) | 11.0 | 11.2 | 8.1 | -2.9 | 11.0 | 12.3 | 8.2 | -2.7 |
| gpt-oss-20b | M1_comp_v2 | 8.4 | 8.5 | 5.5 | -2.9 | 8.4 | 9.7 | 6.7 | -1.7 |
| gpt-oss-20b | M2_comp_v2 | 14.4 | 12.0 | 8.0 | -6.5 | 14.4 | 13.4 | 9.3 | -5.2 |
| ENSEMBLE | main (M1_definition) | 11.3 | 11.5 | 7.9 | -3.4 | 11.3 | 12.1 | 7.8 | -3.5 |
| ENSEMBLE | M1_comp_v2 | 9.9 | 10.4 | 6.9 | -2.9 | 9.9 | 11.5 | 8.5 | -1.3 |
| ENSEMBLE | M2_comp_v2 | 15.3 | 14.5 | 10.0 | -5.3 | 15.3 | 16.1 | 11.1 | -4.2 |

## Either (confidence or complacency)

| Model | Method | Crude Pre | Crude COVID | Crude Post | Crude Δ | Std Pre | Std COVID | Std Post | Std Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phi-4-mini-instruct | main (M1_definition) | 26.0 | 20.2 | 18.5 | -7.5 | 26.0 | 24.2 | 18.9 | -7.1 |
| Phi-4-mini-instruct | M1_comp_v2 | 27.3 | 22.1 | 19.8 | -7.4 | 27.3 | 26.6 | 20.7 | -6.6 |
| Phi-4-mini-instruct | M2_comp_v2 | 26.4 | 21.7 | 19.2 | -7.2 | 26.4 | 26.4 | 20.7 | -5.7 |
| gemma-4-E4B-it | main (M1_definition) | 27.7 | 25.3 | 22.3 | -5.5 | 27.7 | 26.1 | 19.3 | -8.5 |
| gemma-4-E4B-it | M1_comp_v2 | 26.3 | 22.9 | 19.7 | -6.6 | 26.3 | 23.9 | 17.8 | -8.5 |
| gemma-4-E4B-it | M2_comp_v2 | 26.5 | 23.8 | 20.6 | -5.9 | 26.5 | 25.4 | 19.2 | -7.3 |
| Qwen3.5-9B | main (M1_definition) | 28.7 | 24.8 | 21.7 | -6.9 | 28.7 | 25.8 | 21.4 | -7.2 |
| Qwen3.5-9B | M1_comp_v2 | 30.9 | 27.6 | 23.7 | -7.2 | 30.9 | 29.6 | 23.6 | -7.3 |
| Qwen3.5-9B | M2_comp_v2 | 28.5 | 23.8 | 21.2 | -7.3 | 28.5 | 25.0 | 20.8 | -7.7 |
| gpt-oss-20b | main (M1_definition) | 27.2 | 21.9 | 18.2 | -9.0 | 27.2 | 25.7 | 22.2 | -5.0 |
| gpt-oss-20b | M1_comp_v2 | 26.5 | 20.6 | 16.8 | -9.7 | 26.5 | 24.2 | 21.2 | -5.3 |
| gpt-oss-20b | M2_comp_v2 | 27.2 | 21.2 | 16.4 | -10.7 | 27.2 | 25.3 | 21.1 | -6.1 |
| ENSEMBLE | main (M1_definition) | 29.6 | 25.2 | 21.5 | -8.0 | 29.6 | 28.2 | 22.0 | -7.5 |
| ENSEMBLE | M1_comp_v2 | 29.7 | 25.0 | 21.1 | -8.7 | 29.7 | 28.5 | 23.2 | -6.6 |
| ENSEMBLE | M2_comp_v2 | 29.3 | 24.5 | 20.7 | -8.6 | 29.3 | 28.3 | 21.8 | -7.4 |
