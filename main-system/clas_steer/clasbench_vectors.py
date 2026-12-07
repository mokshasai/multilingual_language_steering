"""Download the CLaS-Bench authors' committed Llama mean vectors for the exact B2 reproduction.

Source: github.com/d-gurgurov/CLaS-Bench, CLaS-Bench/identification/data_llama/vector.<lang>.llama
(dict with "steering_vectors" [32, 4096], residual stream hidden_states + residual at each
layer output, about 10M CulturaX tokens per language). Same capture point as our extractor.

Writes vectors/Llama-3.1-8B-Instruct/clasbench/<lang>.pt in our format, so B2 is
    python -m clas_steer.run_steered --track t2 --tier M --kind clasbench --layer 20 --alpha 5

python -m clas_steer.clasbench_vectors
"""

import argparse
import io
import urllib.request
from pathlib import Path

import torch

from clas import languages as L
from clas_steer.steer.plan import save_vectors

URL = "https://raw.githubusercontent.com/d-gurgurov/CLaS-Bench/{rev}/CLaS-Bench/identification/data_llama/vector.{lang}.llama"
# CLaS-Bench codes that differ from the task registry
CODE = {}


def fetch(lang: str, rev: str) -> dict:
    with urllib.request.urlopen(URL.format(rev=rev, lang=CODE.get(lang, lang)), timeout=60) as r:
        return torch.load(io.BytesIO(r.read()), map_location="cpu", weights_only=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", nargs="+", default=L.ALL)
    p.add_argument("--rev", default="HEAD")
    p.add_argument("--out", type=Path, default=Path("vectors/Llama-3.1-8B-Instruct/clasbench"))
    args = p.parse_args()
    failed = []
    for lang in args.langs:
        path = args.out / f"{lang}.pt"
        if path.exists():
            print(f"{lang}: exists")
            continue
        try:
            d = fetch(lang, args.rev)
            v = d["steering_vectors"]
            if tuple(v.shape) != (32, 4096):
                raise ValueError(f"unexpected shape {tuple(v.shape)}")
            save_vectors(path, v, {"model": "meta-llama/Llama-3.1-8B-Instruct", "kind": "clasbench", "lang": lang,
                                   "n_tokens": int(d.get("num_tokens", 0)), "source": URL.format(rev=args.rev, lang=lang)})
            print(f"{lang}: {int(d.get('num_tokens', 0))} tokens -> {path}")
        except Exception as e:
            failed.append(lang)
            print(f"{lang}: FAILED {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
