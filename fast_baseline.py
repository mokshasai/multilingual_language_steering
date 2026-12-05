#!/usr/bin/env python3
"""Batched baseline runner for CLaS Track 1 (fast vLLM continuous batching).

Runs one or more instruction modes (e.g. none, english) across all Track 1 pairs
in a single model load and a single batched model.chat() call.
"""

import argparse
from pathlib import Path

from clas import languages as L
from clas.io_utils import load_questions, write_json
from run_baseline import INSTRUCTIONS


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", default="CohereLabs/tiny-aya-global")
    p.add_argument("--track", default="t1", choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--instructions", nargs="+", default=["none", "english"],
                   choices=list(INSTRUCTIONS))
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = p.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    pairs = L.pairs(args.track, args.t3_target)
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.questions_dir, sources, args.num_questions)
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    model_short = args.model.split("/")[-1]

    msgs = []
    meta = []  # (mode, src, tgt, q_idx, prompt, orig_q)
    # Cache unsteered ("none") outputs per source language since prompt doesn't depend on tgt
    none_srcs_needed = set()
    for mode in args.instructions:
        out_dir = args.out / model_short / track_dir / mode
        fmt = INSTRUCTIONS[mode]
        if mode == "none":
            for src, tgt in pairs:
                path = out_dir / f"{src}_to_{tgt}.json"
                if not path.exists():
                    none_srcs_needed.add(src)
        else:
            for src, tgt in pairs:
                path = out_dir / f"{src}_to_{tgt}.json"
                if path.exists():
                    continue
                for j, q in enumerate(questions[src]):
                    prompt = fmt(q, src, tgt)
                    msgs.append([{"role": "user", "content": prompt}])
                    meta.append((mode, src, tgt, j, prompt, q))

    for src in sorted(none_srcs_needed):
        for j, q in enumerate(questions[src]):
            msgs.append([{"role": "user", "content": q}])
            meta.append(("none", src, "*", j, q, q))

    if not msgs:
        print("All requested outputs already exist.")
        return 0

    print(f"Running {len(msgs)} prompts in one batch for {args.model}...")
    model = LLM(
        model=args.model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=args.max_model_len,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)
    outputs = model.chat(msgs, sampling_params=params)

    grouped = {}
    none_by_src = {}
    for (mode, src, tgt, j, prompt, q), o in zip(meta, outputs):
        text = o.outputs[0].text.strip()
        item = {"question_idx": j, "input": prompt, "output": text, "original_prompt": q}
        if mode == "none":
            none_by_src.setdefault(src, []).append(item)
        else:
            grouped.setdefault((mode, src, tgt), []).append(item)

    for (mode, src, tgt), results in grouped.items():
        path = args.out / model_short / track_dir / mode / f"{src}_to_{tgt}.json"
        write_json(path, {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": f"prompting:{mode}",
            "track": args.track,
            "results": results,
        })

    if "none" in args.instructions:
        for src, tgt in pairs:
            path = args.out / model_short / track_dir / "none" / f"{src}_to_{tgt}.json"
            if path.exists() or src not in none_by_src:
                continue
            write_json(path, {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": "prompting:none",
                "track": args.track,
                "results": none_by_src[src],
            })

    print(f"Done writing batched baselines for {model_short}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
