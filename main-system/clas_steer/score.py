"""Score a generation dir with the official code and write our per-item log.

Uses evaluate.py / evaluate_refusal.py functions unmodified (predict_lang, judge_all,
harmonic, report) and the same judge settings, so scores.json matches the official
scorer; on top it writes a per-output log, results/<model>/<track>/<tag>/log.jsonl.
Run in its own process: the judge and a steered model do not fit on one 24GB GPU.

Several --gen-dir values are judged in one batched pass on a single judge load; each dir
still gets its own results dir.

python -m clas_steer.score --gen-dir generations/Llama-3.1-8B-Instruct/t2/raw_L16+k1.0_S
python -m clas_steer.score --gen-dir generations/<m>/t2/raw_L16+k1.0_S generations/<m>/t2/raw_L20+k1.0_S
python -m clas_steer.score --gen-dir ... --skip-judge          # LFS only
python -m clas_steer.score --gen-dir generations/<m>/bonus/<tag> --refusal
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate as E  # noqa: E402
import evaluate_refusal as ER  # noqa: E402
from clas import languages as L  # noqa: E402
from clas.io_utils import read_json, write_json  # noqa: E402
from clas_steer import diagnostics as D  # noqa: E402


def results_dir_for(gen_dir: Path) -> Path:
    parts = gen_dir.resolve().parts
    if "generations" in parts:
        return ROOT / "results" / Path(*parts[parts.index("generations") + 1:])
    return ROOT / "results" / gen_dir.name


def build_judge(args):
    import torch
    from vllm import LLM

    return LLM(model=args.judge_model, tensor_parallel_size=max(1, torch.cuda.device_count()),
               max_model_len=args.max_model_len, dtype="bfloat16",
               gpu_memory_utilization=args.gpu_memory_utilization, trust_remote_code=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gen-dir", type=Path, nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/<model>/<track>/<tag>")
    p.add_argument("--refusal", action="store_true", help="bonus track: LFS + RR (evaluate_refusal.py)")
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--skip-judge", action="store_true")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--lid-min-confidence", type=float, default=0.9)
    p.add_argument("--judge-min-lfs", type=float, default=None,
                   help="judge only dirs whose track LFS is at least this; the rest are scored LFS-only")
    args = p.parse_args()

    if args.out_dir and len(args.gen_dir) > 1:
        p.error("--out-dir needs a single --gen-dir")
    files_by_dir = {d: sorted(d.glob("*_to_*.json")) for d in args.gen_dir}
    empty = [str(d) for d, fs in files_by_dir.items() if not fs]
    if empty:
        p.error(f"no generation files in {empty}")
    all_files = [f for fs in files_by_dir.values() for f in fs]

    lid, mapping = E.load_lid(), L.flores_to_code()
    judges = ["rr"] if args.refusal else list(E.JUDGES)

    skip = {d: args.skip_judge for d in files_by_dir}
    if args.judge_min_lfs is not None and not args.skip_judge:
        for d, fs in files_by_dir.items():
            lfs = track_lfs(fs, lid, mapping, args.lid_min_confidence)
            skip[d] = lfs < args.judge_min_lfs
            print(f"{d}: LFS {lfs:.3f} -> {'LFS only' if skip[d] else 'judge'}")
    to_judge = [f for d, fs in files_by_dir.items() if not skip[d] for f in fs]
    judged = {k: {f: [None] * len(read_json(f)["results"]) for f in all_files} for k in judges}
    if to_judge:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=512, seed=0)
        judge = build_judge(args)
        out = ({"rr": ER.judge_all(to_judge, judge, params)} if args.refusal
               else E.judge_all(to_judge, judge, params))
        for k in judges:
            judged[k].update(out[k])

    for gen_dir, files in files_by_dir.items():
        out_dir = args.out_dir or results_dir_for(gen_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nscoring {len(files)} pairs from {gen_dir} -> {out_dir}")
        write_scores(args, gen_dir, files, out_dir, lid, mapping, judges, judged, skip[gen_dir])
    return 0


def track_lfs(files, lid, mapping, min_conf) -> float:
    """Track LFS as evaluate.py aggregates it: mean over pairs of the pair hit rate."""
    rates = []
    for f in files:
        data = read_json(f)
        tgt = data["target_language"]
        hits = [E.predict_lang(lid, r["output"], mapping, min_conf) == tgt for r in data["results"]]
        rates.append(sum(hits) / len(hits))
    return sum(rates) / len(rates)


def write_scores(args, gen_dir, files, out_dir, lid, mapping, judges, judged, skip_judge) -> None:
    items, pair_scores = [], {}
    for f in files:
        data = read_json(f)
        src, tgt = data["source_language"], data["target_language"]
        meta_path = f.parent / "_meta" / f"{f.stem}.meta.json"
        meta = {m["question_idx"]: m for m in read_json(meta_path)["items"]} if meta_path.exists() else {}
        rows = []
        for j, r in enumerate(data["results"]):
            out = r["output"]
            pred = E.predict_lang(lid, out, mapping, args.lid_min_confidence)
            top = D.lid_topk(lid, out, 2)
            label, prob = top[0]
            label2, prob2 = top[1] if len(top) > 1 else ("", 0.0)
            m = meta.get(r["question_idx"], {})
            row = {"type": "item", "pair": f.stem, "src": src, "tgt": tgt, "question_idx": r["question_idx"],
                   "pred": pred, "hit": int(pred == tgt), "lid_label": label, "lid_prob": round(prob, 4),
                   "lid_label2": label2, "lid_prob2": round(prob2, 4), **D.letter_shares(out),
                   **({"fa_orth": D.fa_orthography(out)} if tgt == "fa" else {}),
                   "fail": D.fail_type(pred, label, src, tgt, mapping), "low_conf": prob < args.lid_min_confidence,
                   "loop": D.is_loop(out), "dup12": round(D.dup_share(out), 3),
                   "compress_ratio": round(D.compress_ratio(out), 3),
                   "n_chars": len(out), "n_tokens": m.get("n_tokens"), "finish_reason": m.get("finish_reason"),
                   **{k: judged[k][f][j] for k in judges}}
            rows.append(row)
        items += rows

        n = len(rows)
        lfs = sum(r["hit"] for r in rows) / n
        valid = {k: [r[k] for r in rows if r[k] is not None] for k in judges}
        js = {k: (sum(v) / (2 * len(v))) if v else 0.0 for k, v in valid.items()}
        score = {"source": src, "target": tgt, "lfs": lfs, **js,
                 ("rss" if args.refusal else "lss"): E.harmonic(lfs, *js.values()), "n_items": n}
        unparsed = {k: 0 if skip_judge else n - len(v) for k, v in valid.items()}
        score["n_unparsed_judge"] = unparsed["rr"] if args.refusal else unparsed
        pair_scores[f.stem] = score
        items.append({"type": "pair", "pair": f.stem, **score,
                      "fails": {t: sum(r["fail"] == t for r in rows)
                                for t in ("source", "english", "lookalike", "other", "unsure", "unsure_tgt")},
                      "n_low_conf": sum(r["low_conf"] for r in rows),
                      "n_loop": sum(r["loop"] for r in rows),
                      "n_length_cap": sum(r["finish_reason"] == "length" for r in rows),
                      "mean_chars": sum(r["n_chars"] for r in rows) / n,
                      "mean_latin_share": sum(r["latin_share"] for r in rows) / n,
                      "skip_judge": skip_judge})

    (ER.report if args.refusal else E.report)(pair_scores, out_dir)
    with open(out_dir / "log.jsonl", "w", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out_dir / "score_run.json", {"gen_dir": str(gen_dir), "refusal": args.refusal,
                                            "skip_judge": skip_judge, "judge_model": args.judge_model})
    print(f"log -> {out_dir / 'log.jsonl'}")


if __name__ == "__main__":
    raise SystemExit(main())
