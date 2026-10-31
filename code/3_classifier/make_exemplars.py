#!/usr/bin/env python3
"""
make_exemplars.py — export a worksheet of few-shot exemplars for a domain
expert to write rationales for, and validate it once filled in.

WHY EXPERT RATIONALES
---------------------
The auto-generated rationales in cot_scorer.py state a conclusion:

    "The post raises physical availability, which is one of the convenience
     concerns in the 3Cs framework. That is enough to count as convenience
     hesitancy."

That is a verdict wearing the costume of an argument. A model imitating it
learns the sentence shape, not the judgement - which defeats the point of
few-shot chain-of-thought. Rationales written by whoever defined the codebook
carry the actual decision procedure: what in the post mattered, what was
considered and rejected, and where the line sits on borderline cases.

WORKFLOW
    python make_exemplars.py gold.csv --shots 6 --out exemplars.csv
    # expert fills the `rationale` column
    python make_exemplars.py --validate exemplars.csv
    ./run.sh cot gold.csv                       # picks the file up

DESIGN NOTE
-----------
The exemplar FILE defines the holdout. The runner excludes exactly the
source_rows listed here from evaluation, so selection and exclusion cannot
drift apart, and the same exemplars are used by every arm - otherwise a win
for one arm could just be a better set of examples.

Borderline cases are deliberately included: the exemplars are drawn to span
the score range, not just clear-cut posts, because the hard cases are where
a rationale teaches the most.
"""
import argparse
import difflib
import hashlib
import re
import os
import sys
import textwrap

import numpy as np
import pandas as pd

from hesitancy_prompts import CS, FACETS, DEFINITION_Q
from run_hesitancy import COL_TEXT, HESITANCY_POLE, prepare, axis_gold
from csv_io import read_csv_any

RATIONALE_COL = "rationale"


def post_sha(text, n=12):
    """Short content hash of a post.

    source_row is a POSITION in the gold CSV, assigned before filtering. It
    survives shuffling and dedup, but it does NOT survive the CSV being
    re-sorted, appended to, or regenerated. Since the worksheet is edited by
    hand over days while the data may move underneath it, each row also
    carries a hash of its post text, and loading verifies it. A silent
    misalignment here would attach expert rationales to the wrong posts and
    poison the few-shot block without any visible error.
    """
    return hashlib.sha1(str(text)[:2000].encode("utf-8")).hexdigest()[:n]


def guidance(c):
    """Per-axis writing instructions handed to the annotator."""
    fs = "; ".join(f["name"].replace("_", " ") for f in FACETS[c])
    return textwrap.dedent(f"""\
        AXIS: {c}
        Question: {DEFINITION_Q[c]}
        Sub-aspects to weigh: {fs}

        Please write 2-4 sentences per post, in the order you actually decide:
          1. what in the post you attended to (quote or paraphrase it),
          2. which sub-aspect it does or does not engage,
          3. anything you considered and ruled out,
          4. the verdict, phrased as a judgement rather than a rule.
        Write borderline cases as borderline. Do not start with the answer.
        Do not write the words "Answer: Yes" or "Answer: No" - the harness
        appends the verdict from the `label` column.""")


def split_k(k, y):
    """How many Yes and how many No exemplars.

    Guarantees at least one of each - a few-shot block with no negative
    example teaches nothing about where the boundary is - and gives any
    remainder to the MAJORITY class, so the exemplar mix is not wildly
    anti-correlated with the real base rate. On convenience (90% Yes) that
    means 2 Yes / 1 No rather than the reverse.

    Note k//2 per class silently under-delivers on odd k: k=3 gave 1+1=2.
    """
    pos_rate = float(np.mean(y))
    n_pos = k // 2
    n_neg = k // 2
    if k % 2:
        if pos_rate >= 0.5:
            n_pos += 1
        else:
            n_neg += 1
    n_pos = max(1, n_pos)
    n_neg = max(1, n_neg)
    return n_pos, n_neg


def select(texts, y, k, seed=42):
    """k exemplars per axis, spanning easy and borderline cases."""
    rng = np.random.default_rng(seed)
    n_want = dict(zip((1, 0), split_k(k, y)))
    out = []
    for cls in (1, 0):
        idx = np.flatnonzero(y == cls)
        if not len(idx):
            continue
        take = min(n_want[cls], len(idx))
        # spread over post length as a rough proxy for variety, rather than
        # taking whichever rows happen to sort first
        lens = np.array([len(texts[i]) for i in idx])
        order = idx[np.argsort(lens)]
        picks = order[np.linspace(0, len(order) - 1, take).astype(int)]
        out.extend(picks.tolist())
    rng.shuffle(out)
    return out


def export(args):
    """Write a blank worksheet: balanced exemplars per axis, rationale empty."""
    df = read_csv_any(args.gold_csv)
    if COL_TEXT not in df.columns:
        sys.exit(f"'{COL_TEXT}' not in {args.gold_csv}")
    d = prepare(df)
    rows = []
    for c in CS:
        texts, y, meta = axis_gold(d, c, verbose=False)
        if y is None or len(np.unique(y)) < 2:
            print(f"  {c}: skipped (missing or single-class)")
            continue
        picks = select(texts, y, args.shots)
        for i in picks:
            rows.append({
                "axis": c,
                "source_row": int(meta["__row__"].iloc[i]),
                # RAW axis value, the gold CSV's own encoding. The validator
                # below and the annotator both read it that way; writing the
                # hesitancy indicator here instead is what inverted the
                # confidence and convenience exemplars.
                "label": HESITANCY_POLE[c] if y[i] == 1 else -HESITANCY_POLE[c],
                "post_sha": post_sha(texts[i]),
                "post_text": texts[i],
                RATIONALE_COL: "",
            })
        print(f"  {c}: {len(picks)} exemplars "
              f"({sum(y[i] for i in picks)} Yes / "
              f"{len(picks) - sum(y[i] for i in picks)} No)")

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")

    gpath = os.path.splitext(args.out)[0] + "_instructions.txt"
    with open(gpath, "w") as f:
        f.write("HOW TO FILL IN THE `rationale` COLUMN\n")
        f.write("=" * 60 + "\n\n")
        f.write("One row per post. `label` is already assigned: 1 means the "
                "post DOES show hesitancy on that axis, -1 means it does "
                "not. Write the reasoning that leads to that label. If you "
                "disagree with a label, say so in the rationale and flag the "
                "row - a label you cannot justify is worth finding.\n\n")
        for c in CS:
            f.write("\n" + "=" * 60 + "\n" + guidance(c) + "\n")
    print(f"\nwrote {args.out}")
    print(f"      {gpath}")
    print(f"\n{len(out)} rationales to write. These rows are excluded from")
    print("evaluation, so n drops by that many per axis.")


def resolve_check(d, gold_csv):
    """Does every source_row actually land on a usable post for its axis?

    This is the check that was missing. A row is silently dropped at run time
    when the axis is BLANK at that source_row, because each axis only uses
    posts annotated on that axis. The symptom is a one-line WARNING in the log
    and a few-shot block with one example instead of four - which then biases
    the model badly. Catch it here instead.
    """
    from run_hesitancy import prepare, axis_gold
    g = read_csv_any(gold_csv)
    base = prepare(g, verbose=False)
    usable = {}
    for ax in CS:
        t, y, meta = axis_gold(base, ax, verbose=False)
        if y is None:
            continue
        usable[ax] = {int(r): (texts_i, lab) for r, texts_i, lab
                      in zip(meta["__row__"], meta["text"], y)}

    raw = read_csv_any(gold_csv)
    problems, ok = [], 0
    for i, r in d.iterrows():
        ax = r["axis"]
        # source_row can be blank when a repair could not resolve the post.
        try:
            sr = int(float(r["source_row"]))
        except (TypeError, ValueError):
            problems.append((i, ax, -1,
                             "source_row is empty — repair could not resolve "
                             "this post, so it has no row number yet"))
            continue
        if ax not in usable:
            problems.append((i, ax, sr, f"no '{ax}' column in gold"))
            continue
        if sr not in usable[ax]:
            why = "source_row out of range"
            if 0 <= sr < len(raw):
                v = raw.iloc[sr].get(ax)
                if pd.isna(v):
                    why = (f"'{ax}' is BLANK at row {sr} — this post is not in "
                           f"the {ax} dataset, so it can never be an {ax} "
                           f"exemplar. Pick a row where {ax} is filled.")
                else:
                    why = (f"row {sr} exists with {ax}={v} but was filtered "
                           f"out (duplicate text, augmented, or empty body)")
            problems.append((i, ax, sr, why))
            continue
        text, lab = usable[ax][sr]
        # The sheet stores the RAW label (+1/-1). Which raw value counts as
        # hesitant differs per axis, so compare against the axis's pole, not
        # against +1. Comparing to +1 flags every correct confidence and
        # convenience row as a mismatch, since their hesitant pole is -1.
        want = 1 if int(float(r["gold"])) == HESITANCY_POLE[ax] else 0
        if lab != want:
            pole = HESITANCY_POLE[ax]
            problems.append((i, ax, sr,
                             f"label mismatch: your sheet says "
                             f"{int(float(r['gold']))}, gold row {sr} says "
                             f"{pole if lab == 1 else -pole} "
                             f"({'hesitant' if lab else 'not hesitant'}). "
                             f"The post AT ROW {sr} is: "
                             f"\"{str(text)[:110]}...\" — if that is not the "
                             f"post you meant, the source_row is wrong, not "
                             f"the label."))
            continue
        # Use the same tolerance as repair(): a row that repair accepted on a
        # 99% fuzzy match must not then be rejected here for not matching
        # character-for-character.
        a, b = norm(r.get("post_text", "")), norm(text)
        if a:
            sim = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
            if a not in b and b not in a and sim < 0.82:
                problems.append((i, ax, sr,
                                 f"post_text only {sim:.0%} similar to the "
                                 f"post at source_row {sr} — wrong row?"))
                continue
        ok += 1
    return ok, problems


def norm(t):
    """Fold away the differences a spreadsheet round-trip introduces.

    Exact matching fails on a smart quote, a collapsed newline, or a trailing
    space — none of which mean a different post. Normalising before comparing
    recovers those without loosening the match enough to confuse two posts.
    """
    t = str(t).lower().replace("\u2019", "'").replace("\u201c", '"')
    t = t.replace("\u201d", '"').replace("\u2018", "'")
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"[^a-z0-9 ]+", "", t).strip()


def best_match(want, texts, norm_texts, cutoff=0.82, min_lead=0.06):
    """Closest post by similarity, or None when the call is too close.

    Returns (index, score, runner_up_score). A match is only accepted when it
    clears `cutoff` AND beats the runner-up by `min_lead`: on a corpus where
    many posts share boilerplate, a 0.85 match that is barely ahead of a 0.84
    is a coin flip, and picking wrong attaches a rationale to the wrong post.
    """
    w = norm(want)
    if not w:
        return None, 0.0, 0.0
    # difflib is O(n*m); prefilter on length so a long post is not compared
    # against every short one.
    cand = [j for j, t in enumerate(norm_texts)
            if t and 0.4 <= len(t) / max(len(w), 1) <= 2.5]
    if not cand:
        cand = range(len(norm_texts))
    scored = []
    # autojunk=False is REQUIRED here. On sequences over 200 characters
    # difflib treats any element appearing in more than 1% of the sequence as
    # junk; for ordinary prose that is nearly every letter, and the ratio
    # collapses (a one-word edit scored 0.12 instead of 0.99). The failure is
    # silent - it just reports "not found".
    sm = difflib.SequenceMatcher(autojunk=False)
    sm.set_seq2(w)
    for j in cand:
        sm.set_seq1(norm_texts[j])
        if sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff:
            continue
        scored.append((sm.ratio(), j))
    if not scored:
        return None, 0.0, 0.0
    scored.sort(reverse=True)
    top, j = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if top < cutoff or (top - second) < min_lead:
        return None, top, second
    return j, top, second


def repair(path, gold_csv, out):
    """Re-derive source_row from post_text, and report what is unfixable.

    Row numbers get wrong in ordinary ways: counting from 1 instead of 0,
    counting spreadsheet lines (which include the header), or picking a post
    from a filtered view. All of those are recoverable, because post_text says
    which post was actually meant. What is NOT recoverable here is an axis
    that is blank for that post — that is a labelling gap, not a typo, and it
    needs a different post or a new annotation.
    """
    d = read_csv_any(path)
    if "label" in d.columns and "gold" not in d.columns:
        d = d.rename(columns={"label": "gold"})
    if "post_text" not in d.columns:
        sys.exit("cannot repair without a post_text column")

    raw = read_csv_any(gold_csv)
    if COL_TEXT not in raw.columns:
        sys.exit(f"'{COL_TEXT}' not in {gold_csv}")
    texts = raw[COL_TEXT].astype(str).tolist()
    exact = {}
    for i, t in enumerate(texts):
        exact.setdefault(t.strip(), i)
    norm_index = {}
    for i, t in enumerate(texts):
        norm_index.setdefault(norm(t), i)
    norm_texts = [norm(t) for t in texts]

    from run_hesitancy import prepare, axis_gold
    base = prepare(raw, verbose=False)
    annotated = {}
    for ax in CS:
        t, y, meta = axis_gold(base, ax, verbose=False)
        if y is not None:
            annotated[ax] = {int(r): int(v) for r, v in
                             zip(meta["__row__"], y)}

    fixed, notes, offsets = [], [], []
    for i, r in d.iterrows():
        want = str(r["post_text"]).strip()
        old = r.get("source_row")
        hit = exact.get(want)
        if hit is None:                      # whitespace / quote differences
            hit = norm_index.get(norm(want))
            if hit is not None:
                notes.append((i, r["axis"],
                              "matched after normalising whitespace/quotes"))
        if hit is None:                      # truncated or lightly edited text
            key = norm(want)[:80]
            cand = [j for j, t in enumerate(norm_texts)
                    if key and key in t]
            hit = cand[0] if len(cand) == 1 else None
            if hit is None and cand:
                ax0 = r["axis"]
                # Narrow by the axis being annotated: an ambiguous prefix
                # match is often resolvable once rows without that axis go.
                narrowed = [j for j in cand
                            if ax0 in annotated and j in annotated[ax0]]
                if len(narrowed) == 1:
                    hit = narrowed[0]
                # otherwise fall through to fuzzy on the FULL text, which can
                # separate posts that share an opening but differ later
        if hit is None:                      # last resort: fuzzy, full text
            ax0 = r["axis"]
            j, top, second = best_match(want, texts, norm_texts)
            if j is not None:
                hit = j
                notes.append((i, ax0, f"fuzzy match ({top:.0%} similar, "
                                      f"runner-up {second:.0%})"))
            elif top:
                notes.append((i, ax0,
                              f"closest post is only {top:.0%} similar "
                              f"(runner-up {second:.0%}) — too close to call. "
                              f"Paste more of the post text."))
        if hit is None:
            r = r.copy()
            stale = r.get("source_row")
            # Leaving the old number in place is worse than leaving it blank:
            # downstream checks would then validate against whatever post
            # happens to sit at that (wrong) row and report a confusing
            # "label mismatch" instead of "this row was never located".
            if pd.notna(stale) and str(stale).strip() != "":
                notes.append((i, r["axis"],
                              f"post_text not found — CLEARED the old "
                              f"source_row {stale}, because every other row "
                              f"moved and this one almost certainly did too"))
            else:
                notes.append((i, r["axis"], "post_text not found in the gold CSV"))
            r["source_row"] = ""
            fixed.append(r)
            continue

        r = r.copy()
        if pd.notna(old) and int(old) != hit:
            offsets.append(int(hit) - int(old))
            notes.append((i, r["axis"],
                          f"source_row {int(old)} -> {hit}"))
        r["source_row"] = hit

        ax = r["axis"]
        if ax in annotated and hit not in annotated[ax]:
            v = raw.iloc[hit].get(ax)
            notes.append((i, ax, "UNFIXABLE: "
                          + (f"'{ax}' is blank for this post — it is not in "
                             f"the {ax} dataset. Choose another post, or have "
                             f"it annotated on {ax}."
                             if pd.isna(v) else
                             f"post filtered out (duplicate/augmented)")))
        elif ax in annotated:
            pole = HESITANCY_POLE[ax]
            gold_v = pole if annotated[ax][hit] == 1 else -pole
            if int(float(r["gold"])) != gold_v:
                notes.append((i, ax, f"label {int(float(r['gold']))} disagrees "
                                     f"with gold {gold_v} — sheet left as is"))
        fixed.append(r)

    out_df = pd.DataFrame(fixed)
    if "gold" in out_df.columns and "label" not in out_df.columns:
        out_df = out_df.rename(columns={"gold": "label"})
    out_df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"read {path} ({len(d)} rows) -> wrote {out}\n")
    if offsets and len(set(offsets)) == 1:
        print(f"every corrected row moved by the same offset "
              f"({offsets[0]:+d}). That is a systematic off-by-{abs(offsets[0])} "
              f"— likely counting from 1, or counting the header line.\n")
    for i, ax, why in notes:
        mark = "!!" if "UNFIXABLE" in why or "not found" in why else "  "
        print(f"{mark} row {i} [{ax}]: {why}")
    if not notes:
        print("nothing needed changing.")
    print(f"\nNow check it:  ./run.sh checkex {out}   (with GOLD={gold_csv})")


def explain(path, gold_csv):
    """Dump exactly what the checker reads, cell by cell, with no judgement.

    When a reported mismatch disagrees with what you see in the file, the
    fastest way to settle it is to print both sides: the value in the sheet,
    the RAW value in the gold CSV at that row number, and the derived binary
    label with the axis polarity spelled out.
    """
    d = read_csv_any(path)
    if "label" in d.columns and "gold" not in d.columns:
        d = d.rename(columns={"label": "gold"})
    raw = read_csv_any(gold_csv)
    from run_hesitancy import prepare, axis_gold
    base = prepare(raw, verbose=False)
    derived = {}
    for ax in CS:
        t, y, meta = axis_gold(base, ax, verbose=False)
        if y is not None:
            derived[ax] = {int(r): int(v) for r, v in zip(meta["__row__"], y)}

    print(f"sheet: {path}")
    print(f"gold : {gold_csv}  ({len(raw)} rows as loaded by pandas)")
    print()
    for i, r in d.iterrows():
        ax = r["axis"]
        pole = HESITANCY_POLE.get(ax)
        try:
            sr = int(float(r["source_row"]))
        except (TypeError, ValueError):
            print(f"row {i} [{ax}]: source_row is EMPTY")
            print()
            continue
        print(f"row {i} [{ax}]  source_row = {sr}")
        print(f"  sheet label        : {r['gold']}")
        if 0 <= sr < len(raw):
            rawv = raw.iloc[sr].get(ax)
            print(f"  gold CSV [{sr}][{ax}] : {rawv!r}"
                  + ("   <- BLANK" if pd.isna(rawv) else ""))
            body = str(raw.iloc[sr].get(COL_TEXT, ""))[:100]
            print(f"  gold CSV [{sr}] text : {body}...")
        else:
            print(f"  gold CSV [{sr}]      : ROW OUT OF RANGE")
        inds = derived.get(ax, {})
        if sr in inds:
            print(f"  derived label      : {inds[sr]} "
                  f"(1 = hesitant; for {ax}, hesitant means {pole:+d})")
        else:
            print(f"  derived label      : NOT IN THE {ax} DATASET "
                  f"(blank, duplicate, or augmented)")
        try:
            same = int(float(r["gold"])) == (pole if inds.get(sr) == 1
                                             else -pole)
            print(f"  sheet == gold?     : {same}")
        except Exception:
            pass
        print()


def validate(path, gold_csv=None):
    d = read_csv_any(path)
    if "label" in d.columns and "gold" not in d.columns:
        d = d.rename(columns={"label": "gold"})
    if "gold_verdict" in d.columns and "gold" not in d.columns:
        d["gold"] = (d["gold_verdict"].astype(str).str.strip().str.lower()
                     == "yes").astype(int)
    need = {"axis", "source_row", "gold", "post_text", RATIONALE_COL}
    if "post_sha" in d.columns:
        bad = [i for i, r in d.iterrows()
               if post_sha(r["post_text"]) != str(r["post_sha"])]
        if bad:
            print(f"  WARNING: post_text edited in {len(bad)} row(s) "
                  f"({bad[:10]}); the hash no longer matches. Fine if you "
                  f"only fixed whitespace, but the runner will refuse to "
                  f"match these rows.")
    missing = need - set(d.columns)
    if missing:
        sys.exit(f"missing columns: {missing}")

    problems = []
    d[RATIONALE_COL] = d[RATIONALE_COL].fillna("").astype(str)
    for i, r in d.iterrows():
        t = r[RATIONALE_COL].strip()
        if not t:
            problems.append((i, r["axis"], "empty"))
            continue
        if len(t.split()) < 12:
            problems.append((i, r["axis"], f"very short ({len(t.split())} words)"))
        low = t.lower()
        if "answer:" in low:
            problems.append((i, r["axis"],
                             "contains 'Answer:' — the harness appends the "
                             "verdict; remove it"))
        # a rationale that opens with the verdict teaches the model to decide
        # first and justify after, which is the failure mode CoT exists to avoid
        if low.startswith(("yes", "no,", "no ")):
            problems.append((i, r["axis"], "opens with the verdict"))

    print(f"{len(d)} rows, {int((d[RATIONALE_COL].str.strip() != '').sum())} "
          f"filled")
    for c, g in d.groupby("axis"):
        filled = (g[RATIONALE_COL].str.strip() != "").sum()
        wc = g[RATIONALE_COL].str.split().str.len().replace(0, np.nan).mean()
        print(f"  {c:<12} {filled}/{len(g)} filled   "
              f"mean {0 if np.isnan(wc) else wc:.0f} words   "
              f"{int((g['gold'] == HESITANCY_POLE.get(c, 1)).sum())} hesitant / "
              f"{int((g['gold'] != HESITANCY_POLE.get(c, 1)).sum())} not")

    if gold_csv:
        print()
        n_ok, res = resolve_check(d, gold_csv)
        print(f"resolvable against {gold_csv}: {n_ok}/{len(d)}")
        if res:
            print(f"\n{len(res)} row(s) WILL BE DROPPED at run time:")
            for i, ax, sr, why in res:
                print(f"  row {i} [{ax}, source_row {sr}]: {why}")
            print("\nFix these before running — a dropped exemplar silently")
            print("unbalances the few-shot block and skews every prediction.")
            problems.extend([(i, ax, why) for i, ax, sr, why in res])
        # per-axis usable counts
        left = {}
        for i, r in d.iterrows():
            if i not in {x[0] for x in res}:
                left.setdefault(r["axis"], []).append(int(float(r["gold"])))
        print("\nexemplars that will actually be used:")
        for ax in CS:
            v = left.get(ax, [])
            yes = sum(1 for x in v if x == HESITANCY_POLE[ax])
            no = len(v) - yes
            flag = "" if (yes >= 1 and no >= 1) else "   <-- NEEDS BOTH CLASSES"
            print(f"  {ax:<12} {len(v)} ({yes} Yes / {no} No){flag}")

    if problems:
        print(f"\n{len(problems)} issue(s):")
        for i, ax, why in problems[:40]:
            print(f"  row {i} [{ax}]: {why}")
        print("\nThe empty ones just need writing. The others are style "
              "issues that would teach the model the wrong habit.")
        return 1
    print("\nall rationales present and well-formed.")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold_csv", nargs="?")
    ap.add_argument("--shots", type=int, default=4,
                    help="exemplars per axis. Even k splits evenly (4 = 2 Yes "
                         "+ 2 No); an odd k gives the extra one to the "
                         "majority class.")
    ap.add_argument("--out", default="exemplars.csv")
    ap.add_argument("--validate", default=None, metavar="EXEMPLARS_CSV")
    ap.add_argument("--explain", default=None, metavar="EXEMPLARS_CSV",
                    help="print sheet value vs raw gold value per row, so a "
                         "disputed mismatch can be settled by looking")
    ap.add_argument("--repair", default=None, metavar="EXEMPLARS_CSV",
                    help="re-derive source_row from post_text against --gold")
    ap.add_argument("--candidates", default=None, metavar="AXIS",
                    help="list source_rows that are VALID exemplars for this "
                         "axis, with their labels, so you can pick by hand")
    ap.add_argument("--gold", default=None,
                    help="gold CSV to resolve every source_row against. "
                         "Strongly recommended: this is what catches an "
                         "exemplar that will be silently dropped at run time.")
    args = ap.parse_args()
    if args.explain:
        src = args.gold or args.gold_csv
        if not src:
            sys.exit("--explain needs --gold <gold csv>")
        explain(args.explain, src)
        return
    if args.repair:
        src = args.gold or args.gold_csv
        if not src:
            sys.exit("--repair needs --gold <gold csv>")
        repair(args.repair, src, args.out or "exemplars_fixed.csv")
        return
    if args.candidates:
        ax = args.candidates
        if ax not in CS:
            sys.exit(f"--candidates must be one of {CS}")
        src = args.gold or args.gold_csv
        if not src:
            sys.exit("pass the gold CSV too")
        from run_hesitancy import prepare, axis_gold
        base = prepare(read_csv_any(src), verbose=False)
        t, y, meta = axis_gold(base, ax, verbose=False)
        pole = HESITANCY_POLE[ax]
        print(f"{ax}: {len(y)} usable posts "
              f"({int(y.sum())} hesitant / {int((1-y).sum())} not)\n")
        for want, lab in ((1, f"HESITANT ({pole:+d})"),
                          (0, f"NOT hesitant ({-pole:+d})")):
            idx = np.flatnonzero(y == want)[:12]
            print(f"--- {lab} — any of these source_rows works ---")
            for i in idx:
                print(f"  {int(meta['__row__'].iloc[i]):>5}  "
                      f"{str(meta['text'].iloc[i])[:90]}")
            print()
        return
    if args.validate:
        sys.exit(validate(args.validate, args.gold or args.gold_csv))
    if not args.gold_csv:
        ap.error("pass the gold CSV, or --validate exemplars.csv")
    export(args)


if __name__ == "__main__":
    main()