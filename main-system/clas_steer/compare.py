"""Decision rule: paired bootstrap over question indices.

Each --track gives a baseline results dir and a candidate results dir (both scored by
clas_steer.score, same pairs, same questions). Accept if some track gains >= +1.0 LSS
point with its 90% CI lower bound > 0, and no track loses more than 0.5.

python -m clas_steer.compare --track results/<m>/t1/A results/<m>/t1/B --track results/<m>/t2/A results/<m>/t2/B
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from evaluate import harmonic

GAIN, MAX_DROP = 0.010, 0.005


def load_items(results_dir: Path) -> dict:
    """{pair: {question_idx: row}} from log.jsonl."""
    out = defaultdict(dict)
    for line in (results_dir / "log.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["type"] == "item":
            out[r["pair"]][r["question_idx"]] = r
    return dict(out)


def criteria(items: dict) -> list:
    any_row = next(iter(next(iter(items.values())).values()))
    return ["rr"] if "rr" in any_row else ["or", "lq"]


def track_score(items: dict, qs: list, crit: list) -> float:
    """Means-first track score on the question multiset `qs` (equals evaluate.report on all questions)."""
    lfs, js = [], {k: [] for k in crit}
    for rows in items.values():
        sel = [rows[q] for q in qs]
        lfs.append(sum(r["hit"] for r in sel) / len(sel))
        for k in crit:
            v = [r[k] for r in sel if r[k] is not None]
            js[k].append(sum(v) / (2 * len(v)) if v else 0.0)
    n = len(items)
    return harmonic(sum(lfs) / n, *(sum(js[k]) / n for k in crit))


def paired_bootstrap(a: dict, b: dict, draws: int = 1000, seed: int = 0) -> dict:
    if set(a) != set(b):
        raise ValueError(f"pair sets differ: {sorted(set(a) ^ set(b))}")
    qs = sorted(next(iter(a.values())))
    for items in (a, b):
        for pair, rows in items.items():
            if sorted(rows) != qs:
                raise ValueError(f"{pair}: question indices differ")
    crit = criteria(a)
    point = track_score(b, qs, crit) - track_score(a, qs, crit)
    rng = random.Random(seed)
    deltas = sorted(track_score(b, s, crit) - track_score(a, s, crit)
                    for s in ([rng.choice(qs) for _ in qs] for _ in range(draws)))
    return {"base": track_score(a, qs, crit), "cand": track_score(b, qs, crit), "delta": point,
            "ci90": (deltas[int(0.05 * draws)], deltas[int(0.95 * draws) - 1]),
            "p_gain": sum(d > 0 for d in deltas) / draws, "n_questions": len(qs), "n_pairs": len(a)}


def decide(results: list) -> bool:
    gain = any(r["delta"] >= GAIN and r["ci90"][0] > 0 for r in results)
    no_drop = all(r["delta"] >= -MAX_DROP for r in results)
    return gain and no_drop


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", nargs=2, action="append", required=True, metavar=("BASE", "CAND"), type=Path)
    p.add_argument("--draws", type=int, default=1000)
    args = p.parse_args()

    results = []
    for base, cand in args.track:
        a, b = load_items(base), load_items(cand)
        for d, items in ((base, a), (cand, b)):
            first = next(iter(next(iter(items.values())).values()))
            if first.get(criteria(items)[0]) is None:
                print(f"warning: {d} has no judge scores (LFS-only run), its LSS is 0")
        r = paired_bootstrap(a, b, args.draws)
        results.append(r)
        print(f"{cand.name} vs {base.name}: {100 * r['base']:.1f} -> {100 * r['cand']:.1f}  "
              f"delta {100 * r['delta']:+.2f}  90% CI [{100 * r['ci90'][0]:+.2f}, {100 * r['ci90'][1]:+.2f}]  "
              f"P(gain) {r['p_gain']:.2f}  ({r['n_pairs']} pairs x {r['n_questions']} q)")
    verdict = decide(results)
    print(f"\nDECISION RULE: {'ACCEPT' if verdict else 'REJECT'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
