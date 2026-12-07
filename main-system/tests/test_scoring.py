"""Our bootstrap track score must equal the official evaluate.report aggregation."""

import json
import random

import evaluate as E
from clas_steer.compare import decide, load_items, paired_bootstrap, track_score


def synthetic(seed, n_pairs=4, n_q=10, p_hit=0.8):
    rng = random.Random(seed)
    items = {}
    for i in range(n_pairs):
        pair = f"en_to_x{i}"
        items[pair] = {q: {"hit": int(rng.random() < p_hit), "or": rng.choice([0, 1, 2, None]),
                           "lq": rng.choice([0, 1, 2])} for q in range(n_q)}
    return items


def official_overall(items, tmp_path):
    pair_scores = {}
    for pair, rows in items.items():
        rs = list(rows.values())
        lfs = sum(r["hit"] for r in rs) / len(rs)
        js = {}
        for k in ("or", "lq"):
            v = [r[k] for r in rs if r[k] is not None]
            js[k] = sum(v) / (2 * len(v)) if v else 0.0
        pair_scores[pair] = {"source": "en", "target": "de", "lfs": lfs, **js,
                             "lss": E.harmonic(lfs, *js.values())}
    E.report(pair_scores, tmp_path)
    return json.loads((tmp_path / "scores.json").read_text())["overall"]["lss"]


def test_track_score_matches_official(tmp_path):
    items = synthetic(1)
    qs = list(range(10))
    assert abs(track_score(items, qs, ["or", "lq"]) - official_overall(items, tmp_path)) < 1e-12


def test_identical_runs_rejected():
    a = synthetic(2)
    r = paired_bootstrap(a, a, draws=200)
    assert r["delta"] == 0 and not decide([r])


def test_clear_gain_accepted():
    a, b = synthetic(3, p_hit=0.5, n_q=40), synthetic(3, p_hit=0.5, n_q=40)
    for rows in b.values():
        for r in rows.values():
            r["hit"], r["lq"] = 1, 2
    r = paired_bootstrap(a, b, draws=200)
    assert r["delta"] > 0.01 and r["ci90"][0] > 0 and decide([r])


def test_drop_on_other_track_blocks():
    good = {"delta": 0.03, "ci90": (0.01, 0.05)}
    bad = {"delta": -0.006, "ci90": (-0.01, 0.0)}
    assert decide([good]) and not decide([good, bad])


def test_load_items(tmp_path):
    rows = [{"type": "item", "pair": "en_to_de", "question_idx": q, "hit": 1, "or": 2, "lq": 2} for q in range(3)]
    rows.append({"type": "pair", "pair": "en_to_de"})
    (tmp_path / "log.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    items = load_items(tmp_path)
    assert list(items) == ["en_to_de"] and sorted(items["en_to_de"]) == [0, 1, 2]
