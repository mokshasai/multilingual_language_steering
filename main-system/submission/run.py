"""Submission entry point: steered generations for one (model, track) in the task output format.

Reads submission/config.json, takes the organizers' questions as <questions-dir>/<code>.txt
(one question per line, same as data/validation), writes
<out>/<model>/<track>[/t3/<target>]/final/<src>_to_<tgt>.json with the fields of run_baseline.py
(source_language, target_language, model, method, track, results[question_idx, input, output, original_prompt]).

python submission/run.py --model meta-llama/Llama-3.1-8B-Instruct --track t2 --questions-dir data/validation --out generations
python submission/run.py --model ... --track t2 --variant fallback ...      # no position-dependent steering
python submission/run.py --model ... --track t3 --t3-target de ...
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TAG = "final"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--track", required=True, choices=["t1", "t2", "t3", "bonus"])
    p.add_argument("--t3-target", default="ja", choices=["ja", "de", "ru"])
    p.add_argument("--variant", default="default", choices=["default", "fallback"])
    p.add_argument("--questions-dir", type=Path, default=ROOT / "data" / "validation")
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("--vectors", type=Path, default=None, help="default: <package>/vectors/<model>")
    p.add_argument("--max-questions", type=int, default=None, help="default: every question in the files")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    entry = json.loads((ROOT / "submission" / "config.json").read_text())[args.model][args.track]
    config = entry.get(args.variant) or entry.get("default")
    if config is None:
        raise SystemExit(f"{args.model} {args.track}: no configuration ({entry.get('status')})")
    print(f"status: {entry['status']}\nconfig ({args.variant}): {config}")

    n = min(len(f.read_text(encoding="utf-8").splitlines()) for f in args.questions_dir.glob("*.txt"))
    n = min(n, args.max_questions) if args.max_questions else n
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(config, f)
    argv = ["run_steered", "--model", args.model, "--track", args.track, "--tier", "M", "--q-start", "0",
            "--q-end", str(n), "--config", f.name, "--tag", TAG, "--exact-tag", "--questions-dir", str(args.questions_dir),
            "--out", str(args.out), "--vectors", str(args.vectors or ROOT / "vectors" / args.model.split("/")[-1])]
    if args.track == "t3":
        argv += ["--t3-target", args.t3_target]
    if args.dry_run:
        argv += ["--dry-run"]
    from clas_steer import run_steered
    sys.argv = argv
    return run_steered.main()


if __name__ == "__main__":
    raise SystemExit(main())
