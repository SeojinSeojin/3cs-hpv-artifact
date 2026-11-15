# Complacency, test set (n = 100): main vs revised prompts

Prompt sha256: `f92b81eeca51a2d4f4ea530b92cd98a17b7652fb731ca797bb0d70ffaebe3a96` (full text in test/prompts_used.json). Thresholds: matched, from the labelled stage.

Ensemble = at least 2 of 4 models at matched thresholds. Brackets: percentile 95% CI, 1,000 bootstrap resamples over entries (seed 0). Full layout per method in table4_<method>.md.

| quantity | reference | M1_definition | M1_comp_v2 | M2_comp_v2 |
| --- | --- | --- | --- | --- |
| Ensemble Cohen's κ | coder1 | 0.034 [-0.105, 0.267] | 0.135 [-0.066, 0.472] | 0.203 [-0.053, 0.436] |
| Ensemble Cohen's κ | coder2 | 0.177 [-0.033, 0.390] | 0.163 [-0.036, 0.374] | 0.240 [-0.000, 0.461] |
| Ensemble Cohen's κ | coder3 | -0.022 [-0.175, 0.164] | 0.040 [-0.091, 0.196] | 0.087 [-0.108, 0.279] |
| Ensemble Cohen's κ | consensus | 0.115 [-0.102, 0.382] | 0.262 [-0.058, 0.593] | 0.254 [-0.035, 0.500] |
| Ensemble Cohen's κ | majority | 0.040 [-0.135, 0.275] | 0.162 [-0.069, 0.450] | 0.235 [-0.020, 0.477] |
| Ensemble Gwet's AC1 | coder1 | 0.809 [0.706, 0.900] | 0.900 [0.826, 0.958] | 0.801 [0.688, 0.900] |
| Ensemble Gwet's AC1 | coder2 | 0.683 [0.538, 0.804] | 0.742 [0.617, 0.843] | 0.671 [0.528, 0.797] |
| Ensemble Gwet's AC1 | coder3 | 0.500 [0.295, 0.674] | 0.600 [0.421, 0.751] | 0.513 [0.328, 0.688] |
| Ensemble Gwet's AC1 | consensus | 0.805 [0.700, 0.898] | 0.898 [0.822, 0.958] | 0.797 [0.682, 0.891] |
| Ensemble Gwet's AC1 | majority | 0.731 [0.607, 0.846] | 0.833 [0.736, 0.913] | 0.747 [0.624, 0.859] |
| Ensemble ROC-AUC (mean_prob) | coder1 | 0.495 [0.198, 0.792] | 0.520 [0.137, 0.908] | 0.567 [0.218, 0.928] |
| Ensemble ROC-AUC (mean_prob) | coder2 | 0.723 [0.608, 0.823] | 0.693 [0.558, 0.813] | 0.752 [0.629, 0.856] |
| Ensemble ROC-AUC (mean_prob) | coder3 | 0.468 [0.339, 0.598] | 0.487 [0.352, 0.623] | 0.474 [0.345, 0.600] |
| Ensemble ROC-AUC (mean_prob) | consensus | 0.651 [0.418, 0.857] | 0.630 [0.378, 0.856] | 0.742 [0.523, 0.916] |
| Ensemble ROC-AUC (mean_prob) | majority | 0.619 [0.445, 0.774] | 0.658 [0.463, 0.845] | 0.644 [0.476, 0.818] |
| Ensemble agreement | coder1 | 0.840 [0.770, 0.910] | 0.910 [0.860, 0.960] | 0.840 [0.770, 0.910] |
| Ensemble agreement | coder2 | 0.770 [0.680, 0.850] | 0.800 [0.720, 0.870] | 0.770 [0.690, 0.850] |
| Ensemble agreement | coder3 | 0.660 [0.560, 0.760] | 0.710 [0.620, 0.800] | 0.680 [0.580, 0.780] |
| Ensemble agreement | consensus | 0.840 [0.770, 0.910] | 0.910 [0.850, 0.960] | 0.840 [0.770, 0.910] |
| Ensemble agreement | majority | 0.790 [0.710, 0.870] | 0.860 [0.790, 0.920] | 0.810 [0.740, 0.890] |
| Ensemble hesitant rate | - | 0.120 [0.060, 0.190] | 0.050 [0.010, 0.100] | 0.160 [0.090, 0.230] |
| Ensemble pred − ref rate | coder1 | 0.060 [-0.010, 0.140] | -0.010 [-0.060, 0.050] | 0.100 [0.020, 0.170] |
| Ensemble pred − ref rate | coder2 | -0.090 [-0.180, 0.000] | -0.160 [-0.240, -0.080] | -0.050 [-0.150, 0.040] |
| Ensemble pred − ref rate | coder3 | -0.160 [-0.270, -0.060] | -0.230 [-0.330, -0.140] | -0.120 [-0.230, -0.010] |
| Ensemble pred − ref rate | consensus | 0.040 [-0.040, 0.120] | -0.030 [-0.090, 0.030] | 0.080 [0.010, 0.160] |
| Ensemble pred − ref rate | majority | -0.010 [-0.090, 0.080] | -0.080 [-0.150, -0.010] | 0.030 [-0.050, 0.120] |

- M1_definition rebuild vs results/iaa_v2/complacency_test_set.csv: 160 shared cells, max |diff| = 0
