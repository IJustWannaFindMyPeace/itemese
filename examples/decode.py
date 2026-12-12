"""Rank three catalog items with illustrative token scores. No model required."""

CATALOG = {
    ("a_59", "b_16", "c_129"): "银色 PLA",
    ("a_59", "b_16", "c_183"): "白色 PLA",
    ("a_59", "b_16", "c_216"): "透明 PLA",
}
PREFIX = ("a_59", "b_16")
# The highest-scoring token is deliberately absent from this small catalog.
SCORES = {"c_0": 9.0, "c_129": 3.2, "c_183": 2.6, "c_216": 1.4}


def rank_items(prefix, scores, catalog):
    """Return completions for the final position in descending score order."""
    candidates = [prefix + (token,) for token in scores if prefix + (token,) in catalog]
    return sorted(candidates, key=lambda sid: scores[sid[-1]], reverse=True)


if __name__ == "__main__":
    for rank, sid in enumerate(rank_items(PREFIX, SCORES, CATALOG), 1):
        code = "".join(f"<{token}>" for token in sid)
        print(f"{rank}  {code}  {CATALOG[sid]}")
