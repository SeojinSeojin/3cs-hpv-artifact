Task: run the complacency sensitivity analysis (code/6_sensitivity_comp_v2/) on this GPU server and report the results in a pull request. Report numbers only. Do not interpret them.

Context
- Repo: github.com/SeojinSeojin/3cs-hpv-artifact, base branch main. The server is an L40S with a 10-hour session limit and is wiped after every session.
- Read code/6_sensitivity_comp_v2/README.md and run_comp_v2.py first. The code is finished and was checked end to end in --mock mode on CPU. Do not change prompts, methods, thresholds or table code. If something fails, stop and report the error instead of working around it.
- Do not modify, rerun or delete anything from the main analysis: no run_all.sh, no files under results/llm, results/corpus, results/iaa*, results/entries*, results/analysis*.

Two different caches. Keep them apart.
- Step 3 (run_all.sh step 3, code/common/run_hesitancy.py) caches in results/llm/cache/scores.json. That file holds the main M1_definition / M1_naive / M2_facets scores. Step 6 reads results/llm/predictions.csv (built from that run) only to get the M1_definition thresholds and comparison numbers. Treat results/llm/ as read-only.
- The main test-set scores are in results/iaa_llm_scores_cache.csv. Read-only.
- Step 6 (this analysis) never uses those caches. Its scores go to results/sensitivity_comp_v2/scores/<stage>/<model>/<condition>/part_*.csv, keyed by entry_id plus a hash of the prompt (cond_sha). Never pass --cache, never call run_hesitancy.py's main(), and never copy or reuse scores from results/llm/cache for step 6. The prompts are different, so those scores would be wrong. If step 6 reports missing passes, resume the stage script. Do not fill them from another cache.

Before running
1. Check that the inputs listed under "Inputs the server needs" in code/6_sensitivity_comp_v2/README.md exist. If an archive from a previous session exists (sensitivity_comp_v2_*.zip), restore it with RESTORE_ZIP (see README).
2. `source env.sh`. The stage scripts run ./setup.sh if .venv-llm is missing.
3. Sanity check on real tokenizers: `.venv-llm/bin/python code/6_sensitivity_comp_v2/run_comp_v2.py --dry-run --tokenizers download`. All four tokenizers should load (gemma needs transformers >= 5.5, which the venv has). Keep the token-count table for the PR. Do NOT put dry_run_prompts.txt in the PR, because it contains Reddit post text.

Run, in this order, each to completion
4. `bash code/6_sensitivity_comp_v2/stage_a_labelled.sh`
5. `bash code/6_sensitivity_comp_v2/stage_b_test.sh` (final test set; run it only once. Never edit the prompts after this step.)
6. `bash code/6_sensitivity_comp_v2/stage_c_corpus.sh`
The scripts back up after every model (sensitivity_comp_v2_<stage>_<stamp>.zip in the artifact root). If the session might end before a stage finishes, tell the user where the newest archive is so they can copy it off the server. Record the wall-clock time of each stage (results/sensitivity_comp_v2/run_log.jsonl has per-model seconds). Expected scoring time is about 1.5 min for a, 0.5 min for b and 55 min for c, plus model download and load time.
After each stage, check the answer_mass column in labelled_metrics.csv (and the mass__* columns in the score files). Mean mass well below 0.5 for a model means the readout position is wrong, so stop and report it.

Pull request
7. Create branch `sensitivity-comp-v2` from main. Commit:
   - code/6_sensitivity_comp_v2/ (all files, including this prompt file)
   - code/tools/test_set_v2.py (step 6 imports it; it was untracked). Say so in the PR body.
   Do NOT commit code/tools/iaa_either.py, hpv3cs_backup_*.zip, sensitivity_comp_v2_*.zip, anything in data/, any .xlsx, or results/sensitivity_comp_v2/MOCK/.
8. Gitignored results to attach: results/ is in .gitignore, so force-add (`git add -f`) only these small summary files, which contain no post text:
     results/sensitivity_comp_v2/estimate.md
     results/sensitivity_comp_v2/run_log.jsonl
     results/sensitivity_comp_v2/dry_run/token_counts.csv
     results/sensitivity_comp_v2/labelled/{labelled_table.md,labelled_metrics.csv,thresholds.csv,DONE.json}
     results/sensitivity_comp_v2/test/{prompts_used.json,table4_*.md,complacency_test_set_*.csv,test_side_by_side.md,test_side_by_side.csv,DONE.json}
     results/sensitivity_comp_v2/corpus/{corpus_side_by_side.md,corpus_period_rates.csv,corpus_pre_post_change.csv,thresholds_used.csv,DONE.json}
   Before adding, grep each file for post text (columns named text or body, or long quoted strings) and leave out any file that has it. Do not force-add the per-entry files (scores/, *_scores*.csv, entries_*.csv). They stay in the backup archive. Do not upload archives anywhere (no releases, gists or file hosts) unless the user asks.
   Check repo visibility (`gh repo view --json visibility`). If the repo is PUBLIC, stop before pushing and ask the user whether the result files may be published. data/README.md restricts redistribution.
9. Open the PR against main with `gh pr create`. Title: "Complacency sensitivity analysis: M1_comp_v2 / M2_comp_v2". Body, numbers only, no interpretation:
   - What was run: the three stages, the four models, the date, the prompt sha256 (from test/prompts_used.json), and confirmation that results/llm and the main outputs were untouched.
   - Paste in labelled/labelled_table.md, test/test_side_by_side.md and corpus/corpus_side_by_side.md, and link the committed table4_*.md files.
   - The cross-check lines the scripts print: the M1_definition Table 4 rebuild vs results/iaa_v2 (should be max |diff| 0) and the main ENSEMBLE rates vs results/analysis_ensemble/mix.txt (should be 0.0 pp). Report the actual values even if they are not 0.
   - Run times per stage, the token-count table, and anything that failed or was skipped.
   - The name of the full backup archive and where it is (not uploaded).
   If gh is not authenticated on the server, do not try to log in with any credentials you find. Push the branch if git push works, write the PR body to pr_body.md in the artifact root, and give the user the exact `gh pr create` command to run.
10. Final message to the user: PR link (or the fallback above), backup archive path, and any problems.
