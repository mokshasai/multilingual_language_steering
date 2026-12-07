"""Per-language mean residual-stream vectors at every layer.

kind=raw     BOS + plain sentence; mean over all tokens except BOS (position 0,
             the attention sink, has a huge norm and would dominate the mean).
kind=reply   chat template, fixed neutral user turn, sentence teacher-forced as the
             assistant reply; mean over reply tokens only. No language instruction.
refusal      mean(last prompt token | harmful) - mean(last prompt token | harmless),
             both chat-templated. Saved as <out>/refusal.pt.

python -m clas_steer.steer.extract --model meta-llama/Llama-3.1-8B-Instruct --kind raw
python -m clas_steer.steer.extract --model CohereLabs/tiny-aya-global --kind reply --langs de mt
python -m clas_steer.steer.extract --model ... --refusal --harmful h.txt --harmless n.txt
"""

import argparse
import datetime
from pathlib import Path

import torch

from clas import languages as L
from clas.io_utils import read_lines, sha256
from clas_steer.steer.hooks import VLLMSteering
from clas_steer.steer.plan import save_vectors
from clas_steer.vllm_env import make_llm, short_name

REPLY_USER = "Write one sentence."


def sentence_file(lang: str, train_dir: Path, extra_dir: Path) -> Path:
    """Registry codes live in data/train/<code>.txt; look-alike extras in data/train_extra/<flores>.txt."""
    p = train_dir / f"{lang}.txt" if lang in L.REGISTRY else extra_dir / f"{lang}.txt"
    if not p.exists():
        raise FileNotFoundError(f"no sentences for {lang}: {p}")
    return p


def build_inputs(tok, kind: str, sentences: list):
    """Token-id prompts plus the first position to capture (same for every prompt)."""
    if kind == "raw":
        return [tok(s, add_special_tokens=True)["input_ids"] for s in sentences], 1
    prefix = tok.apply_chat_template([{"role": "user", "content": REPLY_USER}],
                                     add_generation_prompt=True, tokenize=True)
    return [list(prefix) + tok(s, add_special_tokens=False)["input_ids"] for s in sentences], len(prefix)


def chat_ids(tok, prompts: list):
    return [list(tok.apply_chat_template([{"role": "user", "content": p}],
                                         add_generation_prompt=True, tokenize=True)) for p in prompts]


def capture_mean(llm, steer: VLLMSteering, ids: list, where: str, min_position: int = 1):
    from vllm import SamplingParams, TokensPrompt

    steer.clear()
    steer.start_capture(where, min_position)
    llm.generate([TokensPrompt(prompt_token_ids=x) for x in ids],
                 SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    cap = steer.stop_capture()
    if not cap["count"]:
        raise RuntimeError("captured 0 tokens: hooks did not fire (check VLLM_USE_V1=0, enforce_eager)")
    return cap["sum"] / cap["count"], cap["count"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--kind", choices=["raw", "reply"], default="raw")
    p.add_argument("--langs", nargs="+", default=L.ALL, help="registry codes or FLORES codes of extras")
    p.add_argument("--train-dir", type=Path, default=Path("data/train"))
    p.add_argument("--extra-dir", type=Path, default=Path("data/train_extra"))
    p.add_argument("-n", "--num-sentences", type=int, default=None, help="default: all (2009)")
    p.add_argument("--out", type=Path, default=None, help="default: vectors/<model>")
    p.add_argument("--refusal", action="store_true")
    p.add_argument("--harmful", type=Path)
    p.add_argument("--harmless", type=Path)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    out = args.out or Path("vectors") / short_name(args.model)

    llm = make_llm(args.model, args.max_model_len)
    tok = llm.get_tokenizer()
    steer = VLLMSteering(llm)
    meta = {"model": args.model, "arch": steer.arch, "num_layers": steer.num_layers,
            "date": datetime.date.today().isoformat()}

    if args.refusal:
        if not (args.harmful and args.harmless):
            p.error("--refusal needs --harmful and --harmless")
        means = {}
        for name, path in (("harmful", args.harmful), ("harmless", args.harmless)):
            prompts = read_lines(path, args.num_sentences)
            means[name], n = capture_mean(llm, steer, chat_ids(tok, prompts), "last")
            meta[f"n_{name}"], meta[f"sha_{name}"] = n, sha256(path)
        save_vectors(out / "refusal.pt", means["harmful"] - means["harmless"],
                     {**meta, "kind": "refusal", "position": "last_prompt_token"})
        print(f"refusal -> {out / 'refusal.pt'}")
        return 0

    for lang in args.langs:
        path = out / args.kind / f"{lang}.pt"
        if path.exists() and not args.overwrite:
            print(f"{lang}: exists, skipping")
            continue
        src = sentence_file(lang, args.train_dir, args.extra_dir)
        sents = read_lines(src, args.num_sentences)
        ids, min_pos = build_inputs(tok, args.kind, sents)
        mean, n_tok = capture_mean(llm, steer, ids, "positions", min_pos)
        save_vectors(path, mean, {**meta, "kind": args.kind, "lang": lang, "n_sentences": len(sents),
                                  "n_tokens": n_tok, "source": str(src), "source_sha": sha256(src),
                                  "reply_user": REPLY_USER if args.kind == "reply" else None})
        print(f"{lang}: {len(sents)} sentences, {n_tok} tokens -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
