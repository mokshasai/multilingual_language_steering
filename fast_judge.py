#!/usr/bin/env python3
"""Score multiple generation directories in a single Qwen3-8B judge load.

Evaluates directory-by-directory (writing scores.json immediately after each)
with bounded max_num_seqs to prevent KV-cache preemption thrashing on 24 GB GPUs.
"""

import os

# Disable vLLM V1 multiprocessing engine so single-GPU L4 KV-cache scheduling remains deterministic.
os.environ.setdefault("VLLM_USE_V1", "0")

import argparse
import json
from pathlib import Path

from clas import languages as L
from clas.io_utils import read_json
from evaluate import JUDGES, JUDGE_USER, harmonic, load_lid, parse_rating, predict_lang, report


def _run_chat(judge, msgs, params):
    try:
        return judge.chat(msgs, sampling_params=params, chat_template_kwargs={"enable_thinking": False})
    except Exception:
        return judge.chat(msgs, sampling_params=params)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gen-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--judge-model", default="Qwen/Qwen3-8B")
    p.add_argument("--max-model-len", type=int, default=3072)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    p.add_argument("--lid-min-confidence", type=float, default=0.9)
    p.add_argument("--chunk-files", type=int, default=10)
    args = p.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    lid, mapping = load_lid(), L.flores_to_code()
    todo_dirs = [d for d in args.gen_dirs if not (d / "scores.json").exists()]
    if not todo_dirs:
        print("All directories already have scores.json.")
        return 0

    print(f"Loading judge {args.judge_model} once for {len(todo_dirs)} dirs (max_num_seqs={args.max_num_seqs})...", flush=True)
    judge = LLM(
        model=args.judge_model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True,
        trust_remote_code=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)

    summary_rows = []
    for idx, d in enumerate(todo_dirs, 1):
        files = sorted(d.glob("*_to_*.json"))
        cache_path = d / ".judge_cache.json"
        cached = read_json(cache_path) if cache_path.exists() else {}

        lfs_map = {}
        file_data = {}
        for f in files:
            data = read_json(f)
            file_data[f] = data
            tgt = data["target_language"]
            hits = [
                predict_lang(lid, r["output"], mapping, args.lid_min_confidence) == tgt
                for r in data["results"]
            ]
            lfs_map[f] = sum(hits) / len(hits)

        todo_files = [f for f in files if f.name not in cached]
        print(
            f"\n[{idx}/{len(todo_dirs)}] Judging {d} ({len(todo_files)}/{len(files)} files remaining)...",
            flush=True,
        )

        chunk_sz = max(1, args.chunk_files)
        for start in range(0, len(todo_files), chunk_sz):
            chunk = todo_files[start:start + chunk_sz]
            msgs, index = [], []
            for f in chunk:
                data = file_data[f]
                src_name = L.get(data["source_language"]).name
                tgt_name = L.get(data["target_language"]).name
                for r in data["results"]:
                    for k, system in JUDGES.items():
                        msgs.append([
                            {"role": "system", "content": system.format(source=src_name, target=tgt_name)},
                            {"role": "user", "content": JUDGE_USER.format(
                                source=src_name, target=tgt_name,
                                question=r["original_prompt"], response=r["output"],
                            )},
                        ])
                        index.append((k, f))

            print(
                f"  chunk {start // chunk_sz + 1}/{(len(todo_files) + chunk_sz - 1) // chunk_sz}: "
                f"{len(chunk)} files ({len(msgs)} prompts)...",
                flush=True,
            )
            outputs = _run_chat(judge, msgs, params)
            chunk_judged = {k: {f: [] for f in chunk} for k in JUDGES}
            for (k, f), o in zip(index, outputs):
                chunk_judged[k][f].append(parse_rating(o.outputs[0].text))
            for f in chunk:
                cached[f.name] = {k: chunk_judged[k][f] for k in JUDGES}
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(cached), encoding="utf-8")
            tmp_path.replace(cache_path)

        pair_scores = {}
        for f in files:
            data = file_data[f]
            valid = {k: [s for s in cached[f.name][k] if s is not None] for k in JUDGES}
            js = {k: (sum(v) / (2 * len(v))) if v else 0.0 for k, v in valid.items()}
            pair_scores[f"{data['source_language']}_to_{data['target_language']}"] = {
                "source": data["source_language"],
                "target": data["target_language"],
                "lfs": lfs_map[f],
                **js,
                "lss": harmonic(lfs_map[f], *js.values()),
                "n_items": len(data["results"]),
                "n_unparsed_judge": {k: len(cached[f.name][k]) - len(v) for k, v in valid.items()},
            }
        report(pair_scores, d)
        if cache_path.exists():
            cache_path.unlink()
        ov = read_json(d / "scores.json")["overall"]
        summary_rows.append((d.name, ov["lfs"], ov["or"], ov["lq"], ov["lss"]))

    print("\n=== OVERALL COMPARISON ===", flush=True)
    for name, lfs, orl, lq, lss in sorted(summary_rows, key=lambda x: -x[4]):
        print(f"  {name:<30} | LFS={lfs:.3f} OR={orl:.3f} LQ={lq:.3f} | LSS={lss:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
