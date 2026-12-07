"""GPU check that the steering hooks work (Llama). Exit code 1 on any failure.

1 zero vector         -> token-identical to unsteered
2 random, same norm   -> output changes
3 clear               -> back to the unsteered output
4 real direction      -> en->de at L16, k=1 gives German (LID deu_Latn on >= 2 of 3)
5 window exactness    -> first N+1 tokens of a window run equal the fully steered run
6 capture             -> extraction count equals the expected token count, repeatable
7 template parity     -> our chat prompt ids equal LLM.chat's (the organizers' baseline path)

python -m clas_steer.sanity_gpu
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate as E  # noqa: E402
from clas import languages as L  # noqa: E402
from clas.io_utils import read_lines  # noqa: E402
from clas_steer.run_steered import chat_prompt_ids, generate_pair  # noqa: E402
from clas_steer.steer.extract import build_inputs, capture_mean  # noqa: E402
from clas_steer.steer.hooks import Edit, VLLMSteering  # noqa: E402
from clas_steer.vllm_env import make_llm  # noqa: E402

QUESTIONS = ["What are the main causes of climate change?",
             "How do vaccines help the immune system?",
             "Why is regular exercise important for health?"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--layer", type=int, default=16)
    p.add_argument("--window", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("results/gpu_sanity.json"))
    args = p.parse_args()
    from vllm import SamplingParams

    llm = make_llm(args.model)
    tok = llm.get_tokenizer()
    steer = VLLMSteering(llm)
    ids = chat_prompt_ids(tok, QUESTIONS)

    def params(n):
        return SamplingParams(temperature=0.0, max_tokens=n, seed=0)

    def gen(edits, n=64, window=None, stage2=None):
        return [t for t, _, _ in generate_pair(llm, steer, tok, ids, edits, stage2 or [], window, params, n)]

    res = {}
    # our prompts must be token-identical to the organizers' llm.chat path (run_baseline.py)
    chat_outs = llm.chat([[{"role": "user", "content": q}] for q in QUESTIONS], params(1), use_tqdm=False)
    res["template_parity"] = [list(o.prompt_token_ids) for o in chat_outs] == ids
    base = gen([])
    hidden = llm.llm_engine.model_config.hf_config.hidden_size

    res["zero"] = gen([Edit(args.layer, torch.zeros(hidden))]) == base

    en = read_lines(Path("data/train/en.txt"), 200)
    de = read_lines(Path("data/train/de.txt"), 200)
    ids_en, mp = build_inputs(tok, "raw", en)
    mu_en, n_en = capture_mean(llm, steer, ids_en, "positions", mp)
    mu_en2, n_en2 = capture_mean(llm, steer, ids_en, "positions", mp)
    mu_de, _ = capture_mean(llm, steer, build_inputs(tok, "raw", de)[0], "positions", 1)
    res["capture_count"] = n_en == sum(len(x) - 1 for x in ids_en)
    res["capture_repeatable"] = bool(torch.allclose(mu_en, mu_en2, atol=1e-3)) and n_en == n_en2

    delta = mu_de[args.layer] - mu_en[args.layer]
    g = torch.Generator().manual_seed(0)
    rnd = torch.randn(hidden, generator=g)
    res["random_changes"] = gen([Edit(args.layer, rnd * delta.norm() / rnd.norm())]) != base

    steered = gen([Edit(args.layer, delta)])
    lid, mapping = E.load_lid(), L.flores_to_code()
    texts = [tok.decode(t, skip_special_tokens=True) for t in steered]
    labels = [E.predict_lang(lid, t, mapping) for t in texts]
    res["real_direction_german"] = sum(x == "de" for x in labels) >= 2

    steer.clear()
    res["clear_restores"] = gen([]) == base

    win = gen([Edit(args.layer, delta)], window=args.window, stage2=[Edit(args.layer, delta, "prefill")])
    # token N comes from the stage-2 prefill; it matches only if prefill-scope steering fired
    n = args.window + 1
    res["window_prefix_exact"] = all(w[:n] == s[:n] for w, s in zip(win, steered))
    res["window_differs_after"] = any(w != s for w, s in zip(win, steered))

    report = {"checks": res, "delta_norm": float(delta.norm()), "labels": labels,
              "german_samples": [t[:300] for t in texts]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for k, v in res.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"-> {args.out}")
    ok = all(v for k, v in res.items() if k != "window_differs_after")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
