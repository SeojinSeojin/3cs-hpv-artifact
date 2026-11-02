"""
communities.py - subreddit groups, taken from the collection categories in
code/0_collect/scrape_reddit.py (SUBREDDIT_CATEGORIES).

The groups were fixed before any data were seen, at collection time, and the
collection cannot be repeated, so analyses use them as they are rather than a
grouping chosen afterwards. Every analysis imports this one mapping.
"""

CATEGORIES = {
    "hpv_focused": ["HPV", "PreCervicalCancer", "Warts", "CervicalCancer"],
    "vaccine_focused": ["VACCINES", "vaxxhappened", "Vaccine", "antivax",
                        "DebateVaccines", "unvaccinated", "skeptic", "StopMandatoryVaccine"],
    "medical": ["AskDocs", "medicine", "PeterAttia", "HeadandNeckCancer",
                "Health", "ScienceBasedParenting", "HNSCC"],
    "womens_health": ["TwoXChromosomes", "TheGirlSurvivalGuide", "WomenOver40", "AskWomenOver30"],
    "general_social": ["MensRights", "AskGaybrosOver30", "AskConservatives", "askgaybros"],
}
ORDER = list(CATEGORIES)
_LOOKUP = {s.lower(): g for g, subs in CATEGORIES.items() for s in subs}

# the vaccine-debate communities, used for the monthly composition covariate
DEBATE = set(CATEGORIES["vaccine_focused"])


def category(subreddit):
    """Collection category of a subreddit ('other' if it is not in the scrape list)."""
    return _LOOKUP.get(str(subreddit).strip().lower(), "other")


def is_debate(subreddit):
    return category(subreddit) == "vaccine_focused"