#!/usr/bin/env python3
"""End-to-end official Track 1 submission runner for CLaS Shared Task (SemEval 2027).

Automatically extracts FLORES-200 steering components (if not cached) and runs
the validated optimal internal intervention for each required Track 1 model:
  - CohereLabs/tiny-aya-global      : diffmean (raw, alpha=3.0, layers 18-35)
  - meta-llama/Llama-3.1-8B-Instruct: hybrid_probe_dm (chat, alpha=0.85, layers 16-23)

Example:
  python run_track1.py --model CohereLabs/tiny-aya-global
  python run_track1.py --model meta-llama/Llama-3.1-8B-Instruct
"""

import argparse
import subprocess
import sys
from pathlib import Path

MODEL_PRESETS = {
    # Cohere2 architecture has large residual norms (~73-192 in layers 18-35),
    # so raw FLORES DiffMean at alpha=3.0 switches language cleanly without hurting fluency.
    "CohereLabs/tiny-aya-global": {
        "method": "diffmean",
        "space": "raw",
        "alpha": 3.0,
        "layer_start": 18,
        "layer_end": 36,
        "schedule": "flat",
        "phase": "all",
        "ablate_beta": 0.0,
        "tag": "diffmean_raw_a3.0",
    },
    # Llama-3.1-8B has 3-4x smaller residual norms (~21-63), so we restrict steering
    # to a narrow middle band (layers 16-23) using chat-aligned Hybrid DiffMean + Probe.
    "meta-llama/Llama-3.1-8B-Instruct": {
        "method": "hybrid_probe_dm",
        "space": "chat",
        "alpha": 0.85,
        "layer_start": 16,
        "layer_end": 24,
        "schedule": "flat",
        "phase": "all",
        "ablate_beta": 0.0,
        "tag": "hybrid_chat_l16-24_a0.85",
    },
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", required=True, choices=list(MODEL_PRESETS))
    p.add_argument("--train-dir", type=Path, default=Path("data/train"))
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=2048)
    args = p.parse_args()

    model_short = args.model.split("/")[-1]
    comp_path = args.artifacts_dir / f"{model_short}_t1_components.pt"
    if not comp_path.exists():
        print(f"Extracting steering components -> {comp_path}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "extract_components.py",
                "-m", args.model,
                "--data-dir", str(args.train_dir),
                "--out-dir", str(args.artifacts_dir),
            ],
            check=True,
        )

    cfg = MODEL_PRESETS[args.model]
    cmd = [
        sys.executable,
        "steer_track1.py",
        "-m", args.model,
        "--components", str(comp_path),
        "--method", cfg["method"],
        "--space", cfg["space"],
        "--alpha", str(cfg["alpha"]),
        "--ablate-beta", str(cfg["ablate_beta"]),
        "--layer-start", str(cfg["layer_start"]),
        "--layer-end", str(cfg["layer_end"]),
        "--schedule", cfg["schedule"],
        "--phase", cfg["phase"],
        "--questions-dir", str(args.questions_dir),
        "--out", str(args.out),
        "--tag", cfg["tag"],
        "--max-tokens", str(args.max_tokens),
        "--max-model-len", str(args.max_model_len),
    ]
    if args.num_questions is not None:
        cmd.extend(["-k", str(args.num_questions)])

    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
