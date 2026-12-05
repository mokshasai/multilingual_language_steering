#!/usr/bin/env python3
"""Multi-method Track 1 sweep in a single model load with immediate LFS scoring."""

import os

os.environ.setdefault("VLLM_USE_V1", "0")

import argparse
from pathlib import Path

import torch

from clas import languages as L
from clas.io_utils import load_questions, write_json
from evaluate import load_lid, predict_lang
from steer_track1 import (
    compute_lape_masks,
    compute_pair_tensors,
    run_batched_vector_steering,
    run_lape_steering,
)


def default_configs(model_name: str, num_layers: int, preset: str = "default"):
    """Return a diverse suite of internal steering configs tailored to model depth."""
    m = model_name.lower()
    if preset == "aya_refine":
        return [
            {"tag": "hybrid_chat_a3.5", "method": "hybrid_probe_dm", "space": "chat", "alpha": 3.5, "ls": 18, "le": 36, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "hybrid_chat_a4.2_bell", "method": "hybrid_probe_dm", "space": "chat", "alpha": 4.2, "ls": 16, "le": 36, "schedule": "bell", "phase": "all", "beta": 0.0},
            {"tag": "hybrid_chat_a4.0_dec_b0.3", "method": "hybrid_probe_dm", "space": "chat", "alpha": 4.0, "ls": 16, "le": 36, "schedule": "bell", "phase": "decode_last", "beta": 0.3},
            {"tag": "lape_a2.0_tgt", "method": "lape", "space": "raw", "alpha": 2.0, "ls": 16, "le": 36, "schedule": "flat", "phase": "all", "beta": 0.0, "lape_sup": False},
        ]
    if preset == "llama_refine":
        return [
            {"tag": "diffmean_chat_l15-25_bell_dec", "method": "diffmean", "space": "chat", "alpha": 0.9, "ls": 15, "le": 26, "schedule": "bell", "phase": "decode_last", "beta": 0.0},
            {"tag": "hybrid_chat_l16-24_a0.85", "method": "hybrid_probe_dm", "space": "chat", "alpha": 0.85, "ls": 16, "le": 24, "schedule": "flat", "phase": "all", "beta": 0.0},
        ]
    if "aya" in m:
        # 36 layers, residual norms ~40..190 in upper half
        mid, end = 18, 36
        return [
            {"tag": "diffmean_raw_a3.0", "method": "diffmean", "space": "raw", "alpha": 3.0, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "diffmean_raw_a5.0", "method": "diffmean", "space": "raw", "alpha": 5.0, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "diffmean_chat_a3.5", "method": "diffmean", "space": "chat", "alpha": 3.5, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "lda_pair_chat_a3.5", "method": "lda_pair", "space": "chat", "alpha": 3.5, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "probe_chat_a3.5", "method": "probe", "space": "chat", "alpha": 3.5, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "pca_sub_raw_a4.0_b0.5", "method": "pca_subspace", "space": "raw", "alpha": 4.0, "ls": mid, "le": end, "schedule": "flat", "phase": "all", "beta": 0.5},
            {"tag": "norm_steer_chat_r0.05_bell", "method": "norm_steer", "space": "chat", "alpha": 0.05, "ls": 16, "le": 35, "schedule": "bell", "phase": "all", "beta": 0.5},
            {"tag": "norm_steer_chat_r0.06_dec", "method": "norm_steer", "space": "chat", "alpha": 0.06, "ls": 16, "le": 35, "schedule": "bell", "phase": "decode_last", "beta": 0.5},
            {"tag": "lape_a2.0_sup", "method": "lape", "space": "raw", "alpha": 2.0, "ls": 16, "le": 36, "schedule": "flat", "phase": "all", "beta": 0.0, "lape_sup": True},
        ]
    else:
        # Llama-3.1-8B-Instruct: 32 layers, raw norms ~24..49 (L16..27).
        # CLaS-Bench uses total added norm ~5..10 (single layer a=5..10 or narrow band a~0.8..1.0).
        return [
            {"tag": "diffmean_raw_l20_a5.0", "method": "diffmean", "space": "raw", "alpha": 5.0, "ls": 20, "le": 21, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "diffmean_raw_l16-24_a1.0", "method": "diffmean", "space": "raw", "alpha": 1.0, "ls": 16, "le": 24, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "diffmean_chat_l16-24_a0.8", "method": "diffmean", "space": "chat", "alpha": 0.8, "ls": 16, "le": 24, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "probe_chat_l16-24_a0.8", "method": "probe", "space": "chat", "alpha": 0.8, "ls": 16, "le": 24, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "hybrid_raw_l16-24_a1.0", "method": "hybrid_probe_dm", "space": "raw", "alpha": 1.0, "ls": 16, "le": 24, "schedule": "flat", "phase": "all", "beta": 0.0},
            {"tag": "norm_steer_raw_r0.025_dec", "method": "norm_steer", "space": "raw", "alpha": 0.025, "ls": 16, "le": 28, "schedule": "bell", "phase": "decode_last", "beta": 0.3},
        ]


def score_lfs_fast(grouped: dict, lid, mapping: dict) -> float:
    pair_lfs = []
    for (_, tgt), results in grouped.items():
        hits = [predict_lang(lid, r["output"], mapping, 0.9) == tgt for r in results]
        pair_lfs.append(sum(hits) / len(hits))
    return sum(pair_lfs) / len(pair_lfs)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--components", type=Path, required=True)
    p.add_argument("-k", "--num-questions", type=int, default=10)
    p.add_argument("--out", type=Path, default=Path("sweep_generations"))
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--preset", default="default", choices=["default", "aya_refine", "llama_refine"])
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    comp = torch.load(args.components, map_location="cpu", weights_only=False)
    langs = comp["langs"]
    lang_to_idx = {c: i for i, c in enumerate(langs)}
    num_layers = comp["num_layers"]
    pairs = L.pairs("t1")
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(Path("data/validation"), sources, args.num_questions)
    model_short = args.model.split("/")[-1]
    configs = default_configs(args.model, num_layers, preset=args.preset)

    lid, mapping = load_lid(), L.flores_to_code()
    lape_masks, lape_boosts = compute_lape_masks(comp["raw"], top_rate=0.02)

    print(f"Loading {args.model} once for {len(configs)} sweep configs (k={args.num_questions})...", flush=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=args.max_model_len,
        max_num_seqs=48,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    is_split_residual = "llama" in args.model.lower()
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)

    summary = []
    for idx, cfg in enumerate(configs, 1):
        tag = cfg["tag"]
        out_dir = args.out / model_short / "t1" / tag
        if all((out_dir / f"{s}_to_{t}.json").exists() for s, t in pairs):
            print(f"[{idx}/{len(configs)}] {tag}: exists, skipping", flush=True)
            continue

        layer_range = range(cfg["ls"], min(cfg["le"], num_layers))
        if cfg["method"] == "lape":
            grouped = run_lape_steering(
                llm, pairs, questions, lang_to_idx, lape_masks, lape_boosts,
                cfg["alpha"], layer_range, cfg.get("lape_sup", False), params,
            )
        else:
            add_all, ablate_all = compute_pair_tensors(
                cfg["method"], cfg["space"], comp, pairs, lang_to_idx,
                cfg["alpha"], cfg["ls"], cfg["le"], cfg["schedule"], cfg["beta"],
            )
            grouped = run_batched_vector_steering(
                llm, pairs, questions, add_all, ablate_all, cfg["beta"],
                layer_range, is_split_residual, params, phase=cfg["phase"],
            )

        lfs = score_lfs_fast(grouped, lid, mapping)
        for (src, tgt), results in grouped.items():
            write_json(out_dir / f"{src}_to_{tgt}.json", {
                "source_language": src,
                "target_language": tgt,
                "model": args.model,
                "method": tag,
                "track": "t1",
                "results": results,
            })
        sample_out = grouped[("ar", "de")][0]["output"][:120].replace("\n", " ")
        print(f"[{idx}/{len(configs)}] {tag:<28} | LFS={lfs:.3f} | ar->de[0]: {sample_out}", flush=True)
        summary.append((tag, lfs))

    print("\n=== SWEEP LFS SUMMARY ===", flush=True)
    for tag, lfs in sorted(summary, key=lambda x: -x[1]):
        print(f"  {tag:<30} LFS={lfs:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
