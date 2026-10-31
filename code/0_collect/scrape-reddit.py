#!/usr/bin/env python3
"""Scrape HPV vaccine-related Reddit posts and comments using PRAW.

Built to survive environments that kill the session after a fixed period of
stdout inactivity (e.g. Lightning AI's ~10-minute idle timeout). A background
heartbeat thread logs a line every HEARTBEAT_SECONDS regardless of what the main
thread is doing, so even a single post whose comment tree takes >10 minutes to
expand (or a long rate-limit backoff) keeps the console active and the server
alive.

Other resilience features:
  * replace_more is bounded so a discussion-heavy subreddit like r/skeptic does
    not fire thousands of extra requests per post.
  * Per-post checkpointing (CSV flush + .progress.json) means a killed session
    resumes partway through a subreddit instead of restarting it.
"""

import csv
import hashlib
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timezone

import praw
import prawcore
from dotenv import load_dotenv

load_dotenv()

# ─── Logging ──────────────────────────────────────────────────────────────────

OUTPUT_PATH = "hpv_reddit_data.csv"
PROGRESS_PATH = ".progress.json"
LOG_PATH = "log.log"

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8", mode="a")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

# ─── Configuration (edit these to change scope or output path) ────────────────

# Resume control: set to a subreddit name to skip every subreddit before it in
# the schedule (useful when an earlier run died partway). Set to None for a
# full run from the beginning. NOTE: fine-grained resume *within* a subreddit is
# handled automatically via PROGRESS_PATH; RESUME_FROM is the coarse override.
RESUME_FROM: str | None = "skeptic"

# How aggressively to expand "MoreComments" nodes in each thread.
#   0     -> do not expand any MoreComments (fastest, drops deep replies)
#   <int> -> expand at most this many MoreComments nodes per post
#   None  -> expand everything (slowest; the original behaviour that made
#            r/skeptic crawl, since each node is an extra API round trip)
MORE_COMMENTS_LIMIT: int | None = 32

# Background heartbeat: log a "still alive" line every this many seconds, no
# matter what the main thread is doing (waiting on the API, sleeping through a
# rate-limit backoff, expanding a huge comment tree). MUST be comfortably below
# the host's idle-shutdown threshold. For Lightning AI's ~10-minute timeout,
# 120s leaves a wide margin.
HEARTBEAT_SECONDS = 120

# Flush the CSV and save progress every N posts within a subreddit, so a killed
# session can resume mid-subreddit rather than re-scraping it from the top.
CHECKPOINT_EVERY = 20

# Set True to surface PRAW/prawcore rate-limit sleep messages ("Sleeping: N
# seconds prior to call"), which confirm the run is backing off rather than
# hung.
DEBUG_PRAWCORE = False

# Keyword groups.  Within each list, longer phrases must appear before any
# token that could be a substring of them so the compiled alternation tries
# multi-word terms first.
_VACCINE_KEYWORDS = [
    "HPV vaccine", "HPV shot",
    "anti-vaccine", "anti-vax", "antivaccine",
    "vaccinations", "vaccination", "vaccinated", "vaccines",
    "vaccine", "unvaxxed", "vaxxed", "Gardasil", "Cervarix",
    "antivax", "pro-vax", "immunization", "vax", "jab", "shot",
]

_HPV_KEYWORDS = [
    "human papillomavirus", "HPV vaccine", "HPV shot",
    "Gardasil", "Cervarix", "HPV",
]

_WOMENS_HEALTH_KEYWORDS = [
    "vaccinations", "vaccination", "vaccinated", "vaccines",
    "vaccine", "immunization", "jab", "shot",
]

_GENERAL_KEYWORDS = [
    "anti-vaccine", "anti-vax", "antivaccine",
    "antivax", "pro-vax",
]

# Each category maps to the subreddits to scrape and the keyword group to apply.
SUBREDDIT_CATEGORIES: dict[str, dict] = {
    "hpv_focused": {
        "subreddits": ["HPV", "PreCervicalCancer", "Warts", "CervicalCancer"],
        "keywords": _VACCINE_KEYWORDS,
    },
    "vaccine_focused": {
        "subreddits": [
            "VACCINES", "vaxxhappened", "Vaccine", "antivax",
            "DebateVaccines", "unvaccinated", "skeptic", "StopMandatoryVaccine",
        ],
        "keywords": _HPV_KEYWORDS,
    },
    "medical_science": {
        "subreddits": [
            "AskDocs", "medicine", "PeterAttia", "HeadandNeckCancer",
            "Health", "ScienceBasedParenting", "HNSCC",
        ],
        "keywords": _HPV_KEYWORDS,
    },
    "womens_health": {
        "subreddits": [
            "TwoXChromosomes", "TheGirlSurvivalGuide",
            "WomenOver40", "AskWomenOver30",
        ],
        "keywords": _WOMENS_HEALTH_KEYWORDS,
    },
    "general_social": {
        "subreddits": [
            "MensRights", "AskGaybrosOver30",
            "AskConservatives", "askgaybros",
        ],
        "keywords": _GENERAL_KEYWORDS,
    },
}

CSV_COLUMNS = [
    "subreddit", "body", "flair", "date_submitted",
    "upvotes", "entry_id", "parent_comment_id", "entry_type", "author_id",
]

# ─── Heartbeat ─────────────────────────────────────────────────────────────────

# Shared, human-readable description of what the main thread is currently doing.
# The heartbeat thread reads this so its log lines are informative rather than a
# bare "still alive".
_status_lock = threading.Lock()
_current_status = "starting up"
_status_since = time.monotonic()


def _set_status(text: str) -> None:
    """Update the status line the heartbeat thread reports."""
    global _current_status, _status_since
    with _status_lock:
        _current_status = text
        _status_since = time.monotonic()


def _start_heartbeat() -> threading.Event:
    """Launch a daemon thread that logs a heartbeat every HEARTBEAT_SECONDS.

    Returns an Event; set it to stop the heartbeat. The thread keeps logging
    even while the main thread blocks on the network or sleeps through a
    rate-limit backoff, which is what prevents an idle-timeout shutdown.
    """
    stop = threading.Event()

    def _beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            with _status_lock:
                status = _current_status
                elapsed = int(time.monotonic() - _status_since)
            logger.info("[heartbeat] still working: %s (%ds in this step)",
                        status, elapsed)

    thread = threading.Thread(target=_beat, name="heartbeat", daemon=True)
    thread.start()
    return stop


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _build_pattern(keywords: list[str]) -> re.Pattern:
    """Compile a case-insensitive word-boundary regex from a keyword list.

    Keywords are sorted longest-first so multi-word phrases are tried before
    their constituent tokens, preventing premature partial matches.
    """
    by_length = sorted(set(keywords), key=len, reverse=True)
    parts = [r"\b" + re.escape(kw) + r"\b" for kw in by_length]
    return re.compile("|".join(parts), re.IGNORECASE)


def _hash_author(author) -> str:
    """Return SHA-256 hex digest of the author name, or '' for deleted accounts."""
    if author is None:
        return ""
    name: str | None = getattr(author, "name", None)
    if not name or name.lower() == "[deleted]":
        return ""
    return hashlib.sha256(name.encode()).hexdigest()


def _to_iso(created_utc: float) -> str:
    return datetime.fromtimestamp(created_utc or 0, tz=timezone.utc).isoformat()


def _parent_comment_id(comment) -> str:
    """Return the parent comment ID (without the 't1_' prefix) if the parent is a
    comment.  Returns '' if the parent is the post itself (prefix 't3_').
    """
    pid: str = getattr(comment, "parent_id", "") or ""
    return pid[3:] if pid.startswith("t1_") else ""


def _load_existing(output_path: str = OUTPUT_PATH) -> tuple[list[dict], set[str]]:
    """Load previously scraped rows so a run can resume without losing data.

    Returns the existing rows (as dicts keyed by CSV_COLUMNS) and the set of
    their entry_ids for global deduplication. Returns empty containers if the
    file does not exist.
    """
    if not os.path.exists(output_path):
        return [], set()
    with open(output_path, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    seen = {r["entry_id"] for r in rows}
    logger.info("Loaded %d existing rows from %s", len(rows), output_path)
    return rows, seen


def _write_csv(rows: list[dict], output_path: str = OUTPUT_PATH) -> None:
    """Persist the current rows to disk, overwriting the CSV with the latest state."""
    directory = os.path.dirname(output_path) or "."
    os.makedirs(directory, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %d rows to %s", len(rows), output_path)


def _load_progress() -> dict:
    """Load the per-subreddit checkpoint, e.g. {'skeptic': {'done_post_ids': [...]}}."""
    if not os.path.exists(PROGRESS_PATH):
        return {}
    try:
        with open(PROGRESS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read %s (%s); starting progress fresh",
                       PROGRESS_PATH, exc)
        return {}


def _save_progress(progress: dict) -> None:
    """Persist the checkpoint atomically (write temp then replace)."""
    tmp = PROGRESS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(progress, fh)
    os.replace(tmp, PROGRESS_PATH)


# ─── PRAW client ──────────────────────────────────────────────────────────────


def _get_reddit() -> praw.Reddit:
    if DEBUG_PRAWCORE:
        logging.getLogger("prawcore").setLevel(logging.DEBUG)
        logging.getLogger("prawcore").addHandler(logging.StreamHandler())
    return praw.Reddit(
        client_id=os.environ["REDDIT_CLIENT_ID"],
        client_secret=os.environ["REDDIT_CLIENT_SECRET"],
        user_agent=os.environ["REDDIT_USER_AGENT"],
        timeout=30,
    )


# ─── Collection ───────────────────────────────────────────────────────────────


def _fetch_posts(sub, subreddit_name: str) -> dict:
    """Pull top/hot/new listings and return unique posts keyed by post ID."""
    posts: dict = {}
    listings = [
        ("top", {"time_filter": "all", "limit": None}),
        ("hot", {"limit": None}),
        ("new", {"limit": None}),
    ]
    for name, kwargs in listings:
        _set_status(f"r/{subreddit_name}: fetching '{name}' listing")
        try:
            for post in getattr(sub, name)(**kwargs):
                posts.setdefault(post.id, post)
        except prawcore.exceptions.PrawcoreException as exc:
            logger.warning("    Listing '%s' failed: %s", name, exc)
    return posts


def _post_row(post, subreddit_name: str, pattern: re.Pattern) -> dict | None:
    """Build a row dict for a post if its title+body matches; else return None."""
    body = f"{post.title}\n\n{post.selftext or ''}".strip()
    if not pattern.search(body):
        return None
    return {
        "subreddit": subreddit_name,
        "body": body,
        "flair": post.link_flair_text or "",
        "date_submitted": _to_iso(post.created_utc),
        "upvotes": post.score,
        "entry_id": f"t3_{post.id}",
        "parent_comment_id": "",
        "entry_type": "post",
        "author_id": _hash_author(post.author),
    }


def _comment_row(comment, subreddit_name: str, pattern: re.Pattern) -> dict | None:
    """Build a row dict for a comment if its body matches; else return None."""
    body: str = getattr(comment, "body", "") or ""
    if body in ("[deleted]", "[removed]", ""):
        return None
    if not pattern.search(body):
        return None
    return {
        "subreddit": subreddit_name,
        "body": body,
        "flair": "",
        "date_submitted": _to_iso(comment.created_utc),
        "upvotes": comment.score,
        "entry_id": f"t1_{comment.id}",
        "parent_comment_id": _parent_comment_id(comment),
        "entry_type": "comment",
        "author_id": _hash_author(comment.author),
    }


def scrape_subreddit(
    reddit: praw.Reddit,
    subreddit_name: str,
    pattern: re.Pattern,
    all_rows: list[dict],
    global_seen: set[str],
    progress: dict,
) -> None:
    """Scrape one subreddit, appending matches to all_rows in place.

    Updates the shared status (so the heartbeat thread can report which post is
    being worked on) and checkpoints (CSV + progress.json) every CHECKPOINT_EVERY
    posts, so a session killed by an idle timeout resumes partway through.
    """
    logger.info("Scraping r/%s ...", subreddit_name)
    _set_status(f"r/{subreddit_name}: opening subreddit")
    try:
        sub = reddit.subreddit(subreddit_name)
        posts = _fetch_posts(sub, subreddit_name)
    except prawcore.exceptions.PrawcoreException as exc:
        logger.warning("  Cannot access r/%s: %s", subreddit_name, exc)
        return

    # Posts already processed for this subreddit in a previous (killed) run.
    sub_progress = progress.setdefault(subreddit_name, {"done_post_ids": []})
    done_ids = set(sub_progress["done_post_ids"])

    post_items = list(posts.values())
    total = len(post_items)
    remaining = [p for p in post_items if p.id not in done_ids]
    logger.info(
        "  r/%s: %d unique posts (%d already done, %d to go) — fetching trees ...",
        subreddit_name, total, len(done_ids), len(remaining),
    )

    matched = 0
    for idx, post in enumerate(remaining, 1):
        _set_status(
            f"r/{subreddit_name}: post {idx}/{len(remaining)} ({post.id})"
        )

        # Check the post itself
        row = _post_row(post, subreddit_name, pattern)
        if row and row["entry_id"] not in global_seen:
            global_seen.add(row["entry_id"])
            all_rows.append(row)
            matched += 1

        # Expand and check all comments. MORE_COMMENTS_LIMIT bounds how many
        # "MoreComments" nodes we expand; this is the main throughput lever
        # since limit=None can fire hundreds of extra requests per post. The
        # heartbeat thread keeps logging even while this call blocks.
        _set_status(
            f"r/{subreddit_name}: expanding comments for post "
            f"{idx}/{len(remaining)} ({post.id})"
        )
        try:
            post.comments.replace_more(limit=MORE_COMMENTS_LIMIT)
        except Exception as exc:  # noqa: BLE001 — catch-all to keep the run going
            logger.warning("  replace_more failed on post %s: %s", post.id, exc)
        else:
            for comment in post.comments.list():
                row = _comment_row(comment, subreddit_name, pattern)
                if row and row["entry_id"] not in global_seen:
                    global_seen.add(row["entry_id"])
                    all_rows.append(row)
                    matched += 1

        done_ids.add(post.id)
        sub_progress["done_post_ids"] = list(done_ids)

        # Per-post progress line (in addition to the time-based heartbeat).
        logger.info(
            "  r/%s [%d/%d] %d matched this subreddit, %d total rows",
            subreddit_name, idx, len(remaining), matched, len(all_rows),
        )

        # Checkpoint: flush CSV + progress so a kill resumes mid-subreddit.
        if idx % CHECKPOINT_EVERY == 0:
            _set_status(f"r/{subreddit_name}: checkpointing to disk")
            _write_csv(all_rows)
            _save_progress(progress)

    # Final flush for this subreddit.
    _write_csv(all_rows)
    _save_progress(progress)
    logger.info("  Done r/%s — %d matched entries this subreddit", subreddit_name, matched)


# ─── Entry point ──────────────────────────────────────────────────────────────


def _build_schedule() -> list[tuple[str, re.Pattern]]:
    """Flatten categories into an ordered (subreddit, pattern) list.

    Keeps the original category/subreddit ordering so RESUME_FROM can skip a
    contiguous prefix without disturbing the rest of the run.
    """
    schedule: list[tuple[str, re.Pattern]] = []
    for config in SUBREDDIT_CATEGORIES.values():
        pattern = _build_pattern(config["keywords"])
        for subreddit_name in config["subreddits"]:
            schedule.append((subreddit_name, pattern))
    return schedule


def _apply_resume(schedule: list[tuple[str, re.Pattern]]) -> list[tuple[str, re.Pattern]]:
    """Trim the schedule to start at RESUME_FROM, if set."""
    if RESUME_FROM is None:
        return schedule
    names = [s for s, _ in schedule]
    if RESUME_FROM not in names:
        raise ValueError(f"RESUME_FROM={RESUME_FROM!r} not in subreddit list")
    start = names.index(RESUME_FROM)
    skipped = names[:start]
    logger.info(
        "Resuming from r/%s (skipping %d already-done: %s)",
        RESUME_FROM, len(skipped), ", ".join(skipped) or "none",
    )
    return schedule[start:]


def main() -> None:
    all_rows, global_seen = _load_existing()
    progress = _load_progress()
    schedule = _apply_resume(_build_schedule())

    stop_heartbeat = _start_heartbeat()
    try:
        reddit = _get_reddit()

        for subreddit_name, pattern in schedule:
            scrape_subreddit(
                reddit, subreddit_name, pattern,
                all_rows, global_seen, progress,
            )

        logger.info("Total matched entries after global dedup: %d", len(all_rows))
        _write_csv(all_rows)
        _save_progress(progress)
    except KeyboardInterrupt:
        logger.exception("Interrupted by user; saved latest CSV snapshot")
        _write_csv(all_rows)
        _save_progress(progress)
        raise
    except Exception:
        logger.exception("Scraper failed; saved latest CSV snapshot")
        _write_csv(all_rows)
        _save_progress(progress)
        raise
    finally:
        stop_heartbeat.set()


if __name__ == "__main__":
    main()