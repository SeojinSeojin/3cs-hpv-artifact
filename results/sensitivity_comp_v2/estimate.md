# Forward passes and expected run time

Passes = entries x 3 conditions (M1_comp_v2: 1, M2_comp_v2: 2) x 4 models. One pass = one prompt; nothing is generated.

| Stage | Entries | Passes / model | Passes total | Mean post chars | Phi-4-mini-instruct (min) | gemma-4-E4B-it (min) | Qwen3.5-9B (min) | gpt-oss-20b (min) | Total scoring (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| labelled | 203 | 609 | 2436 | 484 | 0.2 | 0.2 | 0.4 | 0.6 | 1.4 |
| test | 100 | 300 | 1200 | 245 | 0.1 | 0.1 | 0.2 | 0.2 | 0.5 |
| corpus | 7145 | 21435 | 85740 | 626 | 6.3 | 9.6 | 17.4 | 21.8 | 55.2 |

Timing basis: main corpus run (results/corpus/report_<model>.md), seconds per pass = Phi-4-mini-instruct 16.5 ms, gemma-4-E4B-it 25.2 ms, Qwen3.5-9B 45.4 ms, gpt-oss-20b 56.9 ms. That run used batch size 4 on one GPU; the GPU type is not recorded in the repo. Scaled by prompt length in characters (system + wrapper + question + post) relative to the main run's average prompt. Excludes model download and load time, which recur every session on a wiped server (~49 GB of weights for the four models).
