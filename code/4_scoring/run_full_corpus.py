#!/usr/bin/env python3
"""
run_full_corpus.py — apply the chosen classifier to the whole corpus and
report hesitancy by period.

This is the deployment run, not an experiment: one model, one prompt, one
threshold, all fixed in advance from the labelled results. Nothing here is
selected by looking at the output.

    python run_full_corpus.py --posts all_posts.csv --comments all_comments.csv \
        --gold gold_merged.csv --results results/llm/results.csv

Writes
    corpus_scores.csv   one row per item: id, period, kind, p, pred, in_gold
    corpus_report.md    counts and rates per period, with CIs, plus the
                        relevance-filter audit and token accounting
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

AXES = ["confidence", "complacency"]       # convenience is excluded
MODEL = "google/gemma-4-E4B-it"
METHOD = "M1_definition"
MAX_CHARS = 3000

PERIOD_ORDER = ["PRE_COVID", "COVID", "POST_COVID"]


def read_any(path):
    import ftfy
    last = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "mac-roman", "latin-1"):
        try:
            d = pd.read_csv(path, encoding=enc, low_memory=False)
            if enc not in ("utf-8", "utf-8-sig"):
                print(f"  {os.path.basename(path)}: read as {enc}")
            for c in d.columns:
                if d[c].dtype == object:
                    d[c] = d[c].map(lambda s: ftfy.fix_text(s)
                                    if isinstance(s, str) else s)
            return d
        except UnicodeDecodeError as e:
            last = e
    raise last


def offtopic_col(d):
    """The human off-topic column's name carries stray spaces and newlines
    ('off-topic? \n(Y/N)'), and differs between the posts and comments
    sheets. Match on the stem instead of hardcoding either spelling."""
    for c in d.columns:
        if str(c).strip().lower().startswith("off-topic"):
            return d[c]
    return pd.Series([np.nan] * len(d))


def truthy(s):
    return s.astype(str).str.strip().str.upper().isin(["TRUE", "1", "YES", "Y"])


def to_dt(s):
    """Parse timestamps that mix fractional seconds with plain ones.

    Recent pandas infers one format from the first value and coerces every
    row that does not match it to NaT -- which silently turned 198 of 200
    valid timestamps into nothing. ISO8601 mode accepts both shapes.
    """
    for kw in ({"format": "ISO8601"}, {"format": "mixed"}, {}):
        try:
            t = pd.to_datetime(s, errors="coerce", utc=True, **kw)
            if t.notna().any():
                return t
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(pd.Series([None] * len(s)), utc=True)


def norm_period(labels, times=None, bounds=None):
    """Normalise time_label, and rebuild it from the timestamp where it is
    broken.

    46% of the comment rows carry '#NAME?' -- an Excel formula error frozen
    into the export, not a missing period. Dropping them would throw away
    half the comments; treating '#NAME?' as a period would invent one. The
    timestamp beside it is intact, so the label is recomputed from the date
    using boundaries read off the rows that survived.
    """
    u = labels.astype(str).str.strip().str.upper().str.replace("-", "_")
    good = u.isin(PERIOD_ORDER)
    if times is None or good.all():
        return u.where(good, other="UNKNOWN"), 0, bounds

    t = to_dt(times)
    if bounds is None:
        # latest PRE_COVID date and earliest POST_COVID date among the rows
        # whose label survived; anything between them is COVID.
        pre = t[good & (u == "PRE_COVID")]
        post = t[good & (u == "POST_COVID")]
        if pre.notna().any() and post.notna().any():
            bounds = (pre.max(), post.min())
        else:
            return u.where(good, other="UNKNOWN"), 0, None

    lo, hi = bounds
    rebuilt = pd.Series("UNKNOWN", index=u.index, dtype=object)
    rebuilt[t <= lo] = "PRE_COVID"
    rebuilt[(t > lo) & (t < hi)] = "COVID"
    rebuilt[t >= hi] = "POST_COVID"
    fixed = int(((~good) & (rebuilt != "UNKNOWN")).sum())
    return u.where(good, other=rebuilt), fixed, bounds


def wilson(k, n, z=1.96):
    """Wilson interval. Normal-approximation intervals are wrong at the small
    per-period counts we have for some cells, and can run past 0 or 1."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))



def find_col(d, *stems, required=True):
    """Columns in the sheet carry trailing spaces, newlines and parenthetical
    notes ('Confidence(1, -1)', 'irrelevant topic(i)'). Match on a stem."""
    for stem in stems:
        for c in d.columns:
            if str(c).strip().lower().replace(" ", "").startswith(
                    stem.lower().replace(" ", "")):
                return c
    if required:
        sys.exit(f"could not find a column starting with {stems} in "
                 f"{list(d.columns)}")
    return None


AXIS_STEM = {"confidence": "confidence", "complacency": "complacency",
             "convenience": "convenience"}


def load_sheet(path, sheet=0, relevant_only=True, inspect=False):
    """Load hpv_all.xlsx: one row per post or comment, labelled rows included.

    This is the sheet the labelled set was cut from, so the ids line up and
    the human labels can be compared against the model on the same rows.
    all_posts.csv / all_comments.csv are a different scrape -- 523 of the 542
    labelled ids do not appear in them at all.
    """
    import ftfy
    is_final = path.lower().endswith(".csv")
    d = read_any(path) if is_final else pd.read_excel(path, sheet_name=sheet)
    for c in d.columns:
        if d[c].dtype == object:
            d[c] = d[c].map(lambda s: ftfy.fix_text(s) if isinstance(s, str) else s)

    c_id = find_col(d, "entry_id")
    c_body = find_col(d, "body")
    # hpv_all_final.csv carries 'period' computed from the date; prefer it
    c_pan = (find_col(d, "period", required=False) if is_final else None) \
        or find_col(d, "pandemic", required=False)
    c_date = find_col(d, "date_submitted", "date", required=False)
    c_type = find_col(d, "entry_type", required=False)
    c_irr = find_col(d, "irrelevant", required=False)
    c_par = find_col(d, "parent_comment_id", required=False)
    axes = {a: find_col(d, AXIS_STEM[a], required=False) for a in AXIS_STEM}

    if inspect:
        print(f"rows: {len(d)}")
        print(f"columns: {list(d.columns)}\n")
        for name, c in [("period", c_pan), ("entry_type", c_type),
                        ("irrelevant", c_irr)]:
            if c is not None:
                print(f"{name}  <- '{c}'")
                print(d[c].value_counts(dropna=False).head(10).to_string(), "\n")
        for a, c in axes.items():
            if c is not None:
                print(f"{a}  <- '{c}': "
                      f"{d[c].notna().sum()} labelled, "
                      f"{d[c].value_counts(dropna=True).to_dict()}")
        if c_body is not None:
            L = d[c_body].astype(str).str.len()
            print(f"\nbody chars: median {L.median():.0f}, "
                  f">3000: {(L > MAX_CHARS).sum()}")
        sys.exit(0)

    per, fixed, _ = norm_period(d[c_pan] if c_pan is not None
                                else pd.Series(["?"] * len(d)),
                                d[c_date] if c_date is not None else None)
    if fixed:
        print(f"  rebuilt {fixed} period values from {c_date}")

    out = pd.DataFrame({
        "item_id": d[c_id].astype(str),
        "period": per,
        "kind": (d[c_type].astype(str).str.lower() if c_type is not None
                 else "item"),
        "text": d[c_body].fillna("").astype(str).str.strip(),
        "thread": (d[c_par].astype(str) if c_par is not None else d[c_id].astype(str)),
        "human_offtopic": np.nan,
    })
    # 'irrelevant topic(i)': any mark at all means off-topic.
    # 'i' marks an off-topic item. Cells holding only whitespace are not a
    # mark -- the column is partly annotated, and treating blanks as off-topic
    # would silently drop 153 items that nobody judged.
    if is_final:
        # relevance was decided by build_final.py; old `i` marks no longer apply
        out["relevant"] = True
    elif c_irr is not None:
        mark = d[c_irr].fillna("").astype(str).str.strip().str.lower()
        out["relevant"] = ~mark.isin(["i"])
    else:
        out["relevant"] = True
    # The sheet's own Confidence/Complacency/Convenience columns are an
    # earlier annotation pass (159/125/92 labelled) that was never updated.
    # gold_merged.csv is the current one (261/204/176, with the corrections),
    # and all 542 of its ids appear here, so it is joined on afterwards and
    # the sheet's columns are kept only under sheet_* for reference.
    for a, c in axes.items():
        out[f"sheet_{a}"] = d[c] if c is not None else np.nan

    before = len(out)
    if relevant_only:
        out = out[out["relevant"]]
    out = out[out["text"].str.len() > 0]
    out = out.drop_duplicates("item_id").drop_duplicates("text")
    out["n_chars_raw"] = out["text"].str.len()
    out["truncated"] = out["n_chars_raw"] > MAX_CHARS
    out["text"] = out["text"].str.slice(0, MAX_CHARS)
    print(f"  kept {len(out)} of {before} after relevance / empty / duplicate "
          f"filtering; {int(out['truncated'].sum())} truncated")
    return out.reset_index(drop=True), None


def attach_gold(d, gold_path):
    """Join the current labels on by entry_id."""
    if not os.path.exists(gold_path):
        d["in_gold"] = False
        return d, {}
    g = read_any(gold_path)
    if "entry_id" not in g.columns:
        d["in_gold"] = False
        return d, {}
    gid = g["entry_id"].astype(str)
    lab = {}
    for ax in AXES:
        if ax in g.columns:
            m = dict(zip(gid, g[ax]))
            d[f"gold_{ax}"] = d["item_id"].map(m)
            lab[ax] = m
    d["in_gold"] = d[[f"gold_{a}" for a in AXES if f"gold_{a}" in d]].notna().any(axis=1)
    hit = len(set(gid) & set(d["item_id"]))
    print(f"  gold: {hit} of {len(gid)} labelled ids found in the sheet "
          f"({int(d['in_gold'].sum())} survive the relevance filter)")
    return d, lab


def load_corpus(posts_path, comments_path, relevant_only=True):
    frames = []
    bounds = None

    if posts_path and os.path.exists(posts_path):
        p = read_any(posts_path)
        per_posts, fixed, bounds = norm_period(p["time_label"], p.get("post_time"))
        if fixed:
            print(f"  posts: rebuilt {fixed} broken time_label values from post_time")
        txt = (p.get("title", "").fillna("").astype(str) + "\n\n"
               + p.get("body", "").fillna("").astype(str)).str.strip()
        f = pd.DataFrame({
            "item_id": "t3_" + p["post_id"].astype(str),
            "period": per_posts,
            "kind": "post",
            "text": txt,
            "relevant": truthy(p["relevant"]) if "relevant" in p else True,
            "human_offtopic": offtopic_col(p).values,
        })
        frames.append(f)
        print(f"  posts     {len(f)}")

    if comments_path and os.path.exists(comments_path):
        c = read_any(comments_path)
        per_comments, fixed, _ = norm_period(c["time_label"], c.get("comment_time"),
                                             bounds)
        if fixed:
            print(f"  comments: rebuilt {fixed} broken time_label values "
                  f"from comment_time")
        rel = truthy(c["is_relevant"]) if "is_relevant" in c else True
        # A comment under an off-topic submission is off-topic by inheritance,
        # even when the comment alone reads as on-topic.
        if "post_is_relevant" in c:
            rel = rel & truthy(c["post_is_relevant"])
        f = pd.DataFrame({
            "item_id": "t1_" + c["comment_id"].astype(str),
            "period": per_comments,
            "kind": "comment",
            "text": c["comment_body"].fillna("").astype(str).str.strip(),
            "relevant": rel,
            "human_offtopic": offtopic_col(c).values,
        })
        frames.append(f)
        print(f"  comments  {len(f)}")

    if not frames:
        sys.exit("no input files found")
    d = pd.concat(frames, ignore_index=True)

    audit = relevance_audit(d)

    before = len(d)
    if relevant_only:
        d = d[d["relevant"]]
    d = d[d["text"].str.len() > 0]
    d = d.drop_duplicates("item_id").drop_duplicates("text")
    d["n_chars_raw"] = d["text"].str.len()
    d["truncated"] = d["n_chars_raw"] > MAX_CHARS
    d["text"] = d["text"].str.slice(0, MAX_CHARS)
    print(f"  kept {len(d)} of {before} after relevance / empty / duplicate "
          f"filtering; {int(d['truncated'].sum())} truncated at {MAX_CHARS} chars")
    return d.reset_index(drop=True), audit


def relevance_audit(d):
    """How often does the automatic relevance flag match the human one?

    The flag decides which posts enter the trend at all, so if it errs
    differently across periods it moves the trend by itself. Any human
    off-topic marks in the sheet are the only check available.
    """
    h = d["human_offtopic"]
    if h.isna().all():
        return None
    s = h.astype(str).str.strip().str.upper()
    human_rel = s.isin(["N", "0", "1"])          # N / general / on-topic
    human_off = s.isin(["Y", "-1"])
    have = human_rel | human_off
    if not have.any():
        return None
    sub = pd.DataFrame({"auto": d.loc[have, "relevant"],
                        "human_relevant": human_rel[have],
                        "period": d.loc[have, "period"]})
    rows = []
    for per, g in sub.groupby("period"):
        agree = (g["auto"] == g["human_relevant"]).mean()
        rows.append(dict(period=per, n=len(g), agreement=agree,
                         auto_relevant=g["auto"].mean(),
                         human_relevant=g["human_relevant"].mean()))
    rows.append(dict(period="ALL", n=len(sub),
                     agreement=(sub["auto"] == sub["human_relevant"]).mean(),
                     auto_relevant=sub["auto"].mean(),
                     human_relevant=sub["human_relevant"].mean()))
    return pd.DataFrame(rows)


def thresholds_from_results(path, model):
    """Use the threshold chosen out-of-fold on the labelled data. Picking it
    again on the corpus would be choosing a cut to suit the answer.

    `model` must be the model being scored. (An earlier version matched the
    module default MODEL instead, so every model got Gemma's thresholds.)"""
    out = {}
    if not os.path.exists(path):
        return out
    r = pd.read_csv(path)
    r = r[(r["method"] == METHOD) &
          (r["model"].astype(str).str.split("/").str[-1] == model.split("/")[-1])]
    for ax in AXES:
        s = r[r["axis"] == ax]
        if len(s) and "median_threshold" in s and s["median_threshold"].notna().any():
            out[ax] = float(s["median_threshold"].iloc[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="hpv_all.xlsx",  # or hpv_all_final.csv
                    help="the wide sheet the labelled set was cut from")
    ap.add_argument("--sheet-name", default=0)
    ap.add_argument("--inspect", action="store_true",
                    help="print the sheet's column values and exit, so the "
                         "period and relevance columns can be confirmed "
                         "before a multi-hour run")
    ap.add_argument("--posts", default="all_posts.csv")
    ap.add_argument("--comments", default="all_comments.csv")
    ap.add_argument("--gold", default="gold_merged.csv")
    ap.add_argument("--results", default="results/llm/results.csv")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="4 fits 48GB at 3000 characters; "
                         "raise it only if memory allows")
    ap.add_argument("--threshold", type=float, default=None,
                    help="override; default is the out-of-fold threshold from "
                         "the labelled run, per axis")
    ap.add_argument("--limit", type=int, default=None, help="smoke test")
    ap.add_argument("--no-relevance-filter", action="store_true")
    ap.add_argument("--exclude-gold", action="store_true",
                    help="do not score posts in --gold (they keep their human labels)")
    ap.add_argument("--out", default="corpus_scores.csv")
    ap.add_argument("--report", default="corpus_report.md")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_hesitancy import LLMScorer, HESITANCY_POLE
    from hesitancy_prompts import conditions

    print("loading corpus")
    if args.sheet and os.path.exists(args.sheet):
        d, audit = load_sheet(args.sheet, args.sheet_name,
                              relevant_only=not args.no_relevance_filter,
                              inspect=args.inspect)
    else:
        d, audit = load_corpus(args.posts, args.comments,
                               relevant_only=not args.no_relevance_filter)
    if args.limit:
        d = d.head(args.limit)

    d, gold_lab = attach_gold(d, args.gold)
    if args.exclude_gold:
        n0 = len(d)
        d = d[~d["in_gold"]].reset_index(drop=True)
        print(f"  --exclude-gold: scoring {len(d)} of {n0} (gold posts skipped)")

    thr = thresholds_from_results(args.results, args.model)
    if args.threshold is not None:
        thr = {ax: args.threshold for ax in AXES}
    for ax in AXES:
        thr.setdefault(ax, 0.5)
    print(f"  thresholds {thr}")

    print(f"loading {args.model}")
    scorer = LLMScorer(args.model, args.batch_size)
    tok = scorer.tok

    # Score shortest-first. Batches are padded to their longest member, so a
    # 3000-character post landing in a batch of short comments makes every
    # row in it that long -- which is what blew up 48GB at batch 16. Sorting
    # by length keeps each batch uniform, caps the peak at the few genuinely
    # long batches, and cuts wasted padding. Results are mapped back to the
    # original row order afterwards.
    order = np.argsort(d["text"].str.len().to_numpy(), kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    texts = [d["text"].iloc[i] for i in order]
    t0 = time.time()
    tok_per_axis = {}
    for ax in AXES:
        q = conditions(METHOD, "llm", ax)[0]["text"]
        print(f"scoring {ax}: {len(texts)} items")
        res = scorer.score([(t, q) for t in texts])
        d[f"p_{ax}"] = [res[i]["p"] for i in inv]
        d[f"mass_{ax}"] = [res[i]["answer_mass"] for i in inv]
        d[f"pred_{ax}"] = (d[f"p_{ax}"] > thr[ax]).astype(int)
        # Token accounting from a sample: tokenising every prompt twice would
        # cost more than it reports. The prompt wrapper is a fixed overhead
        # per call, so sample mean x call count is accurate to a few percent.
        sample = texts[:200] if len(texts) > 200 else texts
        lens = [len(tok(scorer._prompt(t, q), add_special_tokens=False)
                    ["input_ids"]) for t in sample]
        tok_per_axis[ax] = (float(np.mean(lens)), float(np.mean(lens)) * len(texts))
    elapsed = time.time() - t0
    tokens_total = sum(v[1] for v in tok_per_axis.values())

    d["pred_any"] = d[[f"pred_{a}" for a in AXES]].max(axis=1)
    d.drop(columns=["human_offtopic"]).to_csv(args.out, index=False,
                                              encoding="utf-8")
    print(f"wrote {args.out}")

    # ---------------------------------------------------------------- report
    L = ["# Corpus-wide hesitancy by period", "",
         f"Model `{args.model}`, prompt `{METHOD}`, "
         f"thresholds {', '.join(f'{a}={thr[a]:.3f}' for a in AXES)} "
         f"(chosen out-of-fold on the labelled set, not on this corpus).",
         f"Texts truncated at {MAX_CHARS} characters.", ""]

    present = [p for p in PERIOD_ORDER if p in set(d["period"])]
    present += sorted(set(d["period"]) - set(PERIOD_ORDER))

    L += ["## Volume", "", "| period | posts | comments | total |", "|---|---|---|---|"]
    for per in present:
        g = d[d["period"] == per]
        L.append(f"| {per} | {(g['kind']=='post').sum()} | "
                 f"{(g['kind']=='comment').sum()} | {len(g)} |")
    L += [f"| **all** | {(d['kind']=='post').sum()} | "
          f"{(d['kind']=='comment').sum()} | {len(d)} |", ""]

    for ax in AXES + ["any"]:
        col = "pred_any" if ax == "any" else f"pred_{ax}"
        name = "Any hesitancy (either axis)" if ax == "any" else ax.capitalize()
        L += [f"## {name}", "",
              "| period | n | flagged | rate | 95% CI |", "|---|---|---|---|---|"]
        for per in present:
            g = d[d["period"] == per]
            k, n = int(g[col].sum()), len(g)
            lo, hi = wilson(k, n)
            L.append(f"| {per} | {n} | {k} | {k/n:.1%} | "
                     f"{lo:.1%} – {hi:.1%} |" if n else f"| {per} | 0 | – | – | – |")
        L.append("")

    # sensitivity: human labels where they exist
    if gold_lab:
        L += ["## Sensitivity: human labels substituted where available", "",
              "The labelled posts are part of this corpus. Replacing the "
              "model's call with the annotator's on those rows shows how much "
              "the trend depends on model error.", "",
              "| axis | period | model rate | with human labels | n human |",
              "|---|---|---|---|---|"]
        for ax in AXES:
            pole = HESITANCY_POLE[ax]
            m = gold_lab.get(ax, {})
            hum = d["item_id"].map(lambda i: m.get(i, np.nan))
            mixed = np.where(hum.notna(), (hum == pole).astype(float),
                             d[f"pred_{ax}"])
            for per in present:
                sel = (d["period"] == per).to_numpy()
                nh = int(hum[sel].notna().sum())
                if sel.sum() == 0:
                    continue
                L.append(f"| {ax} | {per} | {d.loc[sel, f'pred_{ax}'].mean():.1%} "
                         f"| {mixed[sel].mean():.1%} | {nh} |")
        L.append("")

    if audit is not None:
        L += ["## Relevance filter vs human off-topic marks", "",
              "The automatic flag decides what enters the trend at all. If it "
              "errs unevenly across periods, it moves the trend by itself.", "",
              "| period | n checked | agreement | auto kept | human kept |",
              "|---|---|---|---|---|"]
        for _, r in audit.iterrows():
            L.append(f"| {r['period']} | {int(r['n'])} | {r['agreement']:.1%} | "
                     f"{r['auto_relevant']:.1%} | {r['human_relevant']:.1%} |")
        L.append("")
    else:
        L += ["## Relevance filter", "",
              "No human off-topic marks found in the input, so the automatic "
              "flag is unvalidated. Spot-checking ~50 items per period would "
              "say whether it filters evenly.", ""]

    L += ["## Cost", "",
          f"- items scored: {len(d)} x {len(AXES)} axes = {len(d)*len(AXES)} calls",
          f"- prompt tokens (sampled estimate): {tokens_total:,.0f} total",
          *[f"    - {ax}: {v[0]:,.0f} per call x {len(d)} = {v[1]:,.0f}"
            for ax, v in tok_per_axis.items()],
          f"- output tokens: 1 per call (the answer position is read from the "
          f"logits; nothing is generated)",
          f"- wall clock: {elapsed/60:.1f} min on one GPU",
          f"- truncated at {MAX_CHARS} chars: {int(d['truncated'].sum())} items "
          f"({d['truncated'].mean():.1%})",
          "",
          "Local weights, so there is no API cost; tokens are reported because "
          "they set the wall clock and would set the bill if this moved to a "
          "hosted model.", ""]

    with open(args.report, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"wrote {args.report}")


if __name__ == "__main__":
    main()