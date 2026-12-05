# Step 0: collection (not re-runnable to the same result)

`scrape-reddit.py` is the script that collected the corpus (June 29, 2026). It is kept for
transparency, not reproduction: Reddit listings return at most ~1000 posts each, deleted or
removed content disappears, and the API changes, so a new run gives a different corpus. The
analyses start from the collected snapshot, `data/raw/hpv_all.xlsx` (not distributed; see
[data/README.md](../../data/README.md)).

Before a fresh run set `RESUME_FROM = None` (it was left at `"skeptic"` after a resumed run).

```bash
pip install -r requirements-scrape.txt
cp .env.example .env      # fill in Reddit API credentials
python scrape-reddit.py   # -> hpv_reddit_data.csv
```

## How posts were selected (matters for interpretation)

| subreddit group | subreddits | a post/comment is kept if it mentions |
|---|---|---|
| HPV-focused | HPV, PreCervicalCancer, Warts, CervicalCancer | a vaccine term |
| vaccine-focused | VACCINES, vaxxhappened, Vaccine, antivax, DebateVaccines, unvaccinated, skeptic, StopMandatoryVaccine | an HPV term |
| medical | AskDocs, medicine, PeterAttia, HeadandNeckCancer, Health, ScienceBasedParenting, HNSCC | an HPV term |
| women's health | TwoXChromosomes, TheGirlSurvivalGuide, WomenOver40, AskWomenOver30 | a vaccine term (no HPV term required) |
| general social | MensRights, AskGaybrosOver30, AskConservatives, askgaybros | an anti/pro-vax term |

Two consequences:
- Women's-health subreddits were matched on any vaccine word, so most of their posts are not
  about HPV. This is why the relevance filter removes most of them (TwoXChromosomes keeps 17%).
- In HPV-focused subreddits a comment needs only a vaccine word, so HPV is implied by the
  community rather than written. This is why those subreddits are kept by rule (`--keep-subs`).

Comments store `parent_comment_id` only when the parent is another comment; the post a comment
belongs to (`link_id`) was not saved. Thread analyses therefore pair comment to parent comment,
not comment to post. Saving `comment.link_id` in `_comment_row` would fix this in a new scrape.
