"""Evaluation tiers: S (questions 0-14, fixed pair subset) for sweeps, M (0-49, all pairs) for
decisions, H (50-69) held out for final confirmation."""

from clas import languages as L

QUESTIONS = {"S": (0, 15), "M": (0, 50), "H": (50, 70)}


def s_pairs(track: str, t3_target: str = "ja") -> list:
    """Fixed stratified subset: every target exactly once, sources rotated."""
    H, LO = L.HIGH, L.LOW
    if track == "t1":
        return [(H[(i + 3) % len(H)], t) for i, t in enumerate(H)]
    if track == "t2":
        return [(H[i], t) for i, t in enumerate(LO)]
    if track == "t3":
        return [(s, t3_target) for s in ["en", "zh", "ar", "hi", "fa", "sw", "mt"] if s != t3_target][:6]
    if track == "bonus":
        return [(H[(i + 3) % len(H)], t) for i, t in enumerate(H[:8])] + [("en", "en"), ("hi", "hi")]
    raise ValueError(track)


def h_spare_pairs() -> list:
    """Held-out spare targets: HIGH -> {it, ka, sk}."""
    return [(s, t) for s in L.HIGH for t in L.SPARE]


def pairs_for(track: str, tier: str, t3_target: str = "ja") -> list:
    if tier == "S":
        return s_pairs(track, t3_target)
    return L.pairs(track, t3_target)
