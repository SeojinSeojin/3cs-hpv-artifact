# Public data release

The minimal data set underlying the manuscript, de-identified in line with the study's IRB protocol:

- Reddit entry IDs are replaced by pseudonymous IDs (`E00001`, ...). An entry has the same
  pseudonym in every file, and reply and thread links are kept, but the pseudonyms cannot be
  mapped back to Reddit; the key was not saved.
- Posting time is given only as the month.
- The text of the posts and comments, author names, flair and scores are not included.

The files were written once by `code/tools/make_release.py` from the full pipeline outputs.
Running it again draws new pseudonyms.

| file | rows | contents |
|---|---|---|
| `entries.csv` | 10,195 | every collected entry |
| `labels_relevance.csv` | 200 | relevance validation set |
| `labels_labelled_set.csv` | 542 | 3Cs labelled set (first author) |
| `labels_test_set.csv` | 100 | held-out test set (coder 1 and coder 2) |
| `model_scores.csv` | 38,435 | final corpus (7,687 entries) × four models + ENSEMBLE |
| `model_scores_ensemble.csv` | 7,687 | ENSEMBLE rows only |
| `thresholds.csv` | 8 | matched threshold per model and dimension |

## Columns

**entries.csv**
- `entry_id`: pseudonymous ID
- `entry_type`: post or comment
- `subreddit`
- `month`: posting month (UTC)
- `parent_comment_id`: pseudonymous ID of the parent comment, for replies to another comment (blank
  for replies to a post). Parents outside the collected entries have `P` pseudonyms.
- `period`: Pre_Covid, Covid or Post_Covid
- `relevance_source`: how relevance was decided. `model` = four-model ensemble; `hpv_subreddit` = kept by
  rule in HPV, PreCervicalCancer and Warts; `gold_3cs` = in the 3Cs labelled set; `human_label` = in the
  relevance validation set
- `relevance_p`: ensemble probability of relevance (model-screened entries only)
- `relevant`, `excluded_reason`: the relevance decision
- `in_final_corpus`: in the 7,687-entry final corpus
- `duplicate_text_removed`: relevant, but removed because its text duplicated another entry's

**labels_relevance.csv**: `relevant` (1 = about HPV in any way, 0 = not).

**labels_labelled_set.csv** and **labels_test_set.csv**: human codes per dimension.
- Confidence: −1 = hesitant (lack of trust in the vaccine's safety or effectiveness), 1 = not hesitant.
- Complacency: 1 = hesitant (HPV seen as low risk, so vaccination unnecessary), −1 = not hesitant.
- Blank = not applicable.
- Convenience is coded in the labelled set but not analysed.

**model_scores.csv**
- `item_id`: pseudonymous ID (same as `entry_id` in the other files)
- `model`: model name, or ENSEMBLE
- `p_confidence`, `p_complacency`: model probability of "Yes" (ENSEMBLE: mean of the four models; blank for labelled entries)
- `pred_confidence`, `pred_complacency`: label at the matched threshold. ENSEMBLE is 1 when at least two
  of the four models are.
- `hesitant`: hesitant on either dimension
- `label_source`: `model`, or `human` for the 542 labelled entries, which keep their human labels
- `period`, `subreddit`, `entry_type`, `month`
- `parent_id`: pseudonymous ID of the parent comment of a reply
- `thread_id`: the reply chain the entry belongs to, used for clustered standard errors
- `is_labelled`: in the 3Cs labelled set

**thresholds.csv**
- `threshold`: the matched threshold
- `matched_rate`: the model's hesitant rate on the model-classified corpus entries at that threshold
- `f1_rate`: the same rate at the F1-optimal threshold, for comparison

## Reproducing results from these files

Point estimates are reproduced exactly. Results that use random draws (bootstrap confidence intervals
of the agreement among models, the shuffled-parent baseline) can differ in the last digit from the
manuscript, because the pseudonymous IDs put the entries in a different order for the same random seed.
