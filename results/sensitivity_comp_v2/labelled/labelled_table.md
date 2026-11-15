# Complacency, labelled set (n = 203, hesitant 31.0%)

Development check. M1_definition = main analysis (scores from results/llm/predictions.csv). Matched threshold = quantile of the model's score at 1 - annotator hesitant rate (apply_matched_threshold.py); prediction = score > threshold. ROC-AUC CI: percentile bootstrap, 2000 resamples over entries, seed 42. ENSEMBLE = at least 2 of 4 models; its AUC uses the mean of the 4 scores and it has no threshold. M2_comp_v2 score = min(P(A=Yes), 1 - P(B=Yes)). Fire A / Fire B = share of entries with P(Yes) > 0.5 for that facet; A and not B = share with A firing and B not.

Prompt sha256: `f92b81eeca51a2d4f4ea530b92cd98a17b7652fb731ca797bb0d70ffaebe3a96`

| Model | Method | ROC-AUC [95% CI] | Precision | Recall | Macro-F1 | Matched threshold | Pred. rate | Fire A | Fire B | A and not B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Phi-4-mini-instruct | M1_definition | 0.896 [0.849, 0.934] | 0.683 | 0.683 | 0.770 | 0.622 | 0.310 |  |  |  |
| Phi-4-mini-instruct | M1_comp_v2 | 0.831 [0.772, 0.886] | 0.635 | 0.635 | 0.735 | 0.119 | 0.310 |  |  |  |
| Phi-4-mini-instruct | M2_comp_v2 | 0.819 [0.757, 0.873] | 0.587 | 0.587 | 0.701 | 0.562 | 0.310 | 0.419 | 0.049 | 0.379 |
| gemma-4-E4B-it | M1_definition | 0.919 [0.874, 0.958] | 0.806 | 0.794 | 0.856 | 0.202 | 0.305 |  |  |  |
| gemma-4-E4B-it | M1_comp_v2 | 0.912 [0.869, 0.950] | 0.746 | 0.746 | 0.816 | 0.019 | 0.310 |  |  |  |
| gemma-4-E4B-it | M2_comp_v2 | 0.899 [0.847, 0.942] | 0.778 | 0.778 | 0.839 | 0.005 | 0.310 | 0.236 | 0.044 | 0.202 |
| Qwen3.5-9B | M1_definition | 0.912 [0.868, 0.951] | 0.742 | 0.730 | 0.809 | 0.349 | 0.305 |  |  |  |
| Qwen3.5-9B | M1_comp_v2 | 0.810 [0.737, 0.875] | 0.651 | 0.651 | 0.747 | 0.321 | 0.310 |  |  |  |
| Qwen3.5-9B | M2_comp_v2 | 0.904 [0.857, 0.945] | 0.746 | 0.746 | 0.816 | 0.189 | 0.310 | 0.197 | 0.010 | 0.192 |
| gpt-oss-20b | M1_definition | 0.941 [0.903, 0.973] | 0.825 | 0.825 | 0.873 | 0.562 | 0.310 |  |  |  |
| gpt-oss-20b | M1_comp_v2 | 0.869 [0.817, 0.918] | 0.667 | 0.667 | 0.758 | 0.202 | 0.310 |  |  |  |
| gpt-oss-20b | M2_comp_v2 | 0.932 [0.897, 0.961] | 0.778 | 0.778 | 0.839 | 0.622 | 0.310 | 0.360 | 0.005 | 0.355 |
| ENSEMBLE | M1_definition | 0.953 [0.926, 0.977] | 0.800 | 0.889 | 0.883 |  | 0.345 |  |  |  |
| ENSEMBLE | M1_comp_v2 | 0.887 [0.834, 0.931] | 0.704 | 0.794 | 0.811 |  | 0.350 |  |  |  |
| ENSEMBLE | M2_comp_v2 | 0.926 [0.886, 0.958] | 0.725 | 0.794 | 0.820 |  | 0.340 |  |  |  |
