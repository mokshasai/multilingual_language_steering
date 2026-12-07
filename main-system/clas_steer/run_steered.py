"""Generate every pair of a track with activation steering, in the task output format.

The prompt is the bare question (no language instruction). Output files are
generations/<model>/<track>/<tag>/<src>_to_<tgt>.json, exactly what evaluate.py reads.

Window N: stage 1 generates N tokens with every edit on. Unfinished answers go to
stage 2, which re-feeds prompt + those N tokens as a prompt with the language edit
on prefill tokens only, then decodes unsteered. The KV cache therefore equals
"steer prompt + first N generated tokens, then stop". Refusal edits stay always on.

--layer/--k/--window/--beta take several values: every combination runs on one model
load, each into its own tag dir.

python -m clas_steer.run_steered --model meta-llama/Llama-3.1-8B-Instruct --track t2 --tier S --layer 16 --k 1.0
python -m clas_steer.run_steered --model ... --track t2 --tier S --layer 14 16 18 --k 0.75 1.0 1.25   # grid
python -m clas_steer.run_steered --model ... --track t2 --tier M --config my_config.json   # format: steer/plan.py
python -m clas_steer.run_steered --model ... --track t1 --tier M --no-steer                # B0
python -m clas_steer.run_steered --model ... --track t1 --tier S --no-steer --instruction english   # B1 (reference)
python -m clas_steer.run_steered --model ... --track t1 --tier M --no-steer --instruction target_native --monolingual  # C ceiling
"""

import argparse
import itertools
import json
import time
from pathlib import Path

from clas import languages as L
from clas.io_utils import load_questions, write_json
from clas_steer.steer.hooks import VLLMSteering
from clas_steer.steer.plan import MeanStore, build_edits, describe, resolve
from clas_steer.tiers import QUESTIONS, h_spare_pairs, pairs_for
from clas_steer.vllm_env import make_llm, short_name
from run_baseline import INSTRUCTIONS

GRID_KEYS = ("layer", "k", "window", "beta")


def chat_prompt_ids(tok, questions: list) -> list:
    return [list(tok.apply_chat_template([{"role": "user", "content": q}],
                                         add_generation_prompt=True, tokenize=True)) for q in questions]


def generate_pair(llm, steer, tok, ids, edits_full, edits_stage2, window, params_fn, max_tokens):
    """Returns per-item (token_ids, finish_reason, stage) lists."""
    from vllm import TokensPrompt

    def run(prompts, n):
        outs = llm.generate([TokensPrompt(prompt_token_ids=x) for x in prompts], params_fn(n), use_tqdm=False)
        return [(list(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in outs]

    if window == 0:
        # prompt-only steering: language edit on prefill tokens, decode unsteered (refusal stays on)
        steer.set(edits_stage2) if edits_stage2 else steer.clear()
        return [(t, f, 2) for t, f in run(ids, max_tokens)]
    steer.set(edits_full) if edits_full else steer.clear()
    if window is None or window >= max_tokens:
        return [(t, f, 1) for t, f in run(ids, max_tokens)]

    first = run(ids, window)
    todo = [i for i, (_, f) in enumerate(first) if f == "length"]
    result = [(t, f, 1) for t, f in first]
    if todo:
        steer.set(edits_stage2) if edits_stage2 else steer.clear()
        second = run([ids[i] + first[i][0] for i in todo], max_tokens - window)
        for i, (t, f) in zip(todo, second):
            result[i] = (first[i][0] + t, f, 2)
    return result


def build_configs(args) -> list:
    """One config per combination of the grid values (a single config without a grid)."""
    base = json.loads(args.config.read_text()) if args.config else {}
    for key in ("kind", "alpha"):
        if getattr(args, key) is not None:
            base[key] = getattr(args, key)
    if args.neighbour is not None:
        base["neighbours"] = dict(x.split("=", 1) for x in args.neighbour)
    keys = [k for k in GRID_KEYS if getattr(args, k) is not None]
    grid = [{**base, **dict(zip(keys, vals))} for vals in itertools.product(*(getattr(args, k) for k in keys))]
    if args.refusal_layer is None:
        if args.refusal_k is not None:
            raise SystemExit("--refusal-k needs --refusal-layer")
        return grid
    # bonus track: refusal vector (always on) at each (layer, k) of the refusal grid
    path = str(args.refusal_path or (args.vectors or Path("vectors") / short_name(args.model)) / "refusal.pt")
    return [{**c, "refusal": {"path": path, "layer": rl, "k": rk}}
            for c in grid for rl in args.refusal_layer for rk in (args.refusal_k or [1.0])]


def run_tag(args, config: dict) -> str:
    if args.tag:
        tag = args.tag
    elif args.no_steer:
        tag = "nosteer" if args.instruction == "none" else f"prompt-{args.instruction}"
        tag += "_mono" if args.monolingual else ""
    else:
        g = resolve(config, "__global__")
        tag = describe(g, "x", "y")
        if g["beta"] and g["neighbours"]:
            tag += f"+nb{len(g['neighbours'])}_b{g['beta']}"
    if args.exact_tag:
        return tag
    return f"{tag}_{args.tier}{'spare' if args.spares else ''}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--track", required=True, choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=L.T3_TARGETS)
    p.add_argument("--tier", choices=["S", "M", "H"], default="S")
    p.add_argument("--spares", action="store_true", help="H tier only: HIGH -> it/ka/sk instead of track pairs")
    p.add_argument("--monolingual", action="store_true", help="tgt -> tgt for every target of the track (C ceiling)")
    p.add_argument("--q-start", type=int, default=None, help="override the tier's question range")
    p.add_argument("--q-end", type=int, default=None)
    p.add_argument("--config", type=Path, default=None, help="steering config JSON (see steer/plan.py)")
    p.add_argument("--no-steer", action="store_true", help="B0: no edits, same generation path")
    p.add_argument("--instruction", default="none", choices=list(INSTRUCTIONS),
                   help="B1/C reference runs only, with --no-steer (prompting is not allowed in submissions)")
    p.add_argument("--kind", default=None)
    p.add_argument("--layer", type=int, nargs="+", default=None)
    p.add_argument("--k", type=float, nargs="+", default=None)
    p.add_argument("--alpha", type=float, default=None, help="B2 reproduction only")
    p.add_argument("--window", type=int, nargs="+", default=None)
    p.add_argument("--beta", type=float, nargs="+", default=None)
    p.add_argument("--neighbour", nargs="*", default=None, metavar="TGT=LANG", help="e.g. ru=bul_Cyrl")
    p.add_argument("--refusal-layer", type=int, nargs="+", default=None,
                   help="bonus: add vectors/<model>/refusal.pt at these layers (grid, always on)")
    p.add_argument("--refusal-k", type=float, nargs="+", default=None, help="refusal strengths (grid, default 1.0)")
    p.add_argument("--refusal-path", type=Path, default=None,
                   help="refusal vector file (default vectors/<model>/refusal.pt); a non-default stem shows in the tag")
    p.add_argument("--vectors", type=Path, default=None, help="default: vectors/<model>")
    p.add_argument("--tag", default=None, help="default: built from the config")
    p.add_argument("--exact-tag", action="store_true", help="use --tag as the directory name, no tier suffix (submission)")
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="experimental; the task uses plain greedy decoding")
    p.add_argument("--dry-run", action="store_true", help="print pairs and resolved configs, no model")
    args = p.parse_args()

    configs = build_configs(args)
    if args.instruction != "none" and not args.no_steer:
        p.error("--instruction is for unsteered reference runs: add --no-steer")
    if args.no_steer and len(configs) > 1:
        p.error("--no-steer takes no grid")
    if args.tag and len(configs) > 1:
        p.error("--tag names one run; a grid builds its own tags")
    if any(c.get("overrides") for c in configs) and not args.tag:
        p.error("configs with per-target overrides need an explicit --tag")
    if args.spares and (args.tier != "H" or args.track not in ("t1", "t2")):
        p.error("--spares is for the H tier of t1/t2 only")
    pairs = h_spare_pairs() if args.spares else pairs_for(args.track, args.tier, args.t3_target)
    if args.monolingual:
        pairs = [(t, t) for t in sorted({t for _, t in pairs})]
    q0, q1 = QUESTIONS[args.tier]
    q0 = args.q_start if args.q_start is not None else q0
    q1 = args.q_end if args.q_end is not None else q1

    model_name = short_name(args.model)
    track_dir = args.track if args.track != "t3" else f"t3/{args.t3_target}"
    runs = [(c, args.out / model_name / track_dir / run_tag(args, c)) for c in configs]
    for config, out_dir in runs:
        print(f"{args.track.upper()} tier {args.tier}: {len(pairs)} pairs, questions {q0}..{q1 - 1} -> {out_dir}")
        if args.dry_run:
            for s, t in pairs:
                print(f"  {s} -> {t}: {'none' if args.no_steer else describe(resolve(config, t), s, t)}")
    if args.dry_run:
        return 0

    from vllm import SamplingParams

    llm = make_llm(args.model, args.max_model_len, args.gpu_memory_utilization)
    tok = llm.get_tokenizer()
    steer = VLLMSteering(llm)
    means = MeanStore(args.vectors or Path("vectors") / model_name)
    sources = sorted({s for s, _ in pairs})
    questions = {c: qs[q0:q1] for c, qs in load_questions(args.questions_dir, sources).items()}

    def params_fn(n):
        return SamplingParams(temperature=0.0, max_tokens=n, seed=0,
                              repetition_penalty=args.repetition_penalty)

    for r, (config, out_dir) in enumerate(runs, 1):
        print(f"\n=== run {r}/{len(runs)}: {out_dir}")
        write_json(out_dir / "_meta" / "run.json", {
            "args": {k: str(v) for k, v in vars(args).items()}, "config": config, "tag": out_dir.name,
            "questions": [q0, q1], "pairs": pairs, "arch": steer.arch, "num_layers": steer.num_layers})
        unsteered = {}
        for i, (src, tgt) in enumerate(pairs, 1):
            path = out_dir / f"{src}_to_{tgt}.json"
            if path.exists():
                print(f"[{i}/{len(pairs)}] {src}->{tgt}: exists, skipping")
                continue
            cfg = resolve(config, tgt)
            if args.no_steer:
                full, stage2, window, method = [], [], None, (
                    "steer:none" if args.instruction == "none" else f"prompting:{args.instruction}")
            else:
                full = build_edits(cfg, means, src, tgt, "all")
                stage2 = build_edits(cfg, means, src, tgt, "prefill")
                window, method = cfg["window"], f"steer:{describe(cfg, src, tgt)}"
            qs = questions[src]
            prompts = [INSTRUCTIONS[args.instruction](q, src, tgt) for q in qs]
            t0 = time.time()
            # no steering + bare question: the output depends only on the source, so generate once per source
            reused = args.no_steer and args.instruction == "none" and src in unsteered
            gens = unsteered[src] if reused else generate_pair(
                llm, steer, tok, chat_prompt_ids(tok, prompts), full, stage2, window, params_fn, args.max_tokens)
            if args.no_steer and args.instruction == "none":
                unsteered[src] = gens
            outputs = [tok.decode(t, skip_special_tokens=True).strip() for t, _, _ in gens]
            write_json(path, {
                "source_language": src, "target_language": tgt, "model": args.model,
                "method": method, "track": args.track,
                "results": [{"question_idx": q0 + j, "input": pr, "output": o, "original_prompt": q}
                            for j, (q, pr, o) in enumerate(zip(qs, prompts, outputs))],
            })
            write_json(out_dir / "_meta" / f"{src}_to_{tgt}.meta.json", {
                "config": cfg if not args.no_steer else None, "seconds": round(time.time() - t0, 1),
                "reused_unsteered": reused,
                "items": [{"question_idx": q0 + j, "n_tokens": len(t), "finish_reason": f, "stage": st}
                          for j, (t, f, st) in enumerate(gens)],
            })
            print(f"[{i}/{len(pairs)}] {src}->{tgt}: {len(outputs)} generations ({time.time() - t0:.0f}s)")
        print(f"done -> {out_dir}")

    steer.clear()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
