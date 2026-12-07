# Language steering for CLaS (SemEval 2027): Tracks 1 and 2

This repository contains our system for the CLaS shared task on language-specific steering. Given a question in one language, the model has to answer in a different target language, and the switch has to come from an intervention inside the model, not from the prompt. We steer two models, `meta-llama/Llama-3.1-8B-Instruct` and `CohereLabs/tiny-aya-global`, by adding a language direction to the residual stream at one decoder layer during generation.

This submission covers Track 1 (10 high-resource languages, 90 pairs) and Track 2 (high-resource sources to 10 lower-resource targets, 100 pairs) for both models.

## Two approaches

This repository holds two systems built for the same task.

- **`main-system/`** (described in this document): one decoder layer, a mean-difference vector scaled by the distance between the two languages, and a generation window for Llama Track 2. Covers Tracks 1 and 2 on both models.
- **`second-approach/`**: Track 1 only. It adds unit-normalized directions over a band of layers: difference-in-means on layers 18-35 for tiny-aya, and a mix of difference-in-means and linear-probe directions from chat-formatted activations on layers 16-23 for Llama. Its own `README.md` and `EXPERIMENTS.md` document it.

Track 1 LSS on the same questions (0-9, all 90 pairs), same judge model and prompts:

| model | `main-system` | `second-approach` |
|---|---|---|
| Llama-3.1-8B | 0.959 | **0.967** |
| tiny-aya-global | **0.980** | 0.973 |

The two are level on Track 1: each is ahead on one model, by less than the roughly 0.9 points that re-judging alone can move a score. We chose `main-system` as the main work because it also covers Track 2, uses the same one-layer method on both models, and needs only small stored vectors (16 MB, included). On its full question set `second-approach` reaches 0.956 (Llama) and 0.971 (tiny-aya) over 70 questions; the main-system numbers below use questions 0-49, so those two sets of figures are not directly comparable.

## Task and scoring

Each output is scored with the organizers' `evaluate.py`, which we use unmodified:

- **LFS** (language forcing): fastText NLLB language ID on the whole output; it counts only if the top label is the target with confidence at least 0.9.
- **OR** (output relevance) and **LQ** (language quality): Qwen3-8B as judge, 0 to 2 each, rescaled to 0 to 1.
- The track score (**LSS**) is the harmonic mean of the three, each averaged over pairs first.

Decoding is fixed by the task: greedy, at most 1024 new tokens, the model's own chat template, and the bare question as the prompt.

## Method

**Steering vector.** For every language we compute the mean residual-stream activation at each layer over 2009 FLORES-200 sentences (dev and devtest). For a pair (source s, target t) we add

    delta = k * (mu_t - mu_s)

to the residual stream after one decoder layer, at every token. With k = 1 this moves the mean source activation exactly onto the mean target activation. This is the difference-in-means ("DiffMean") direction used in CLaS-Bench, but scaled by the actual distance between the two languages, not by a fixed norm. A fixed norm means very different relative strengths at different layers and for different pairs.

**Window (Llama Track 2 only).** We steer the prompt and the first N = 16 generated tokens, then let the model continue unsteered. It is implemented in two stages:

1. Generate 16 tokens with the edit on.
2. Re-feed the prompt plus those tokens as a new prompt, with the edit applied to the prefill tokens only, and decode the rest without steering.

The resulting KV cache is exactly what one pass of "steer the first 16 tokens, then stop" would produce.

**Implementation.** The edits are torch forward hooks on the vLLM decoder layers (`clas_steer/steer/hooks.py`), controlled through `LLM.apply_model`, so they also work with tensor parallelism. vLLM 0.10.1 must run with `VLLM_USE_V1=0`, `enforce_eager=True` and `enable_prefix_caching=False`:

- torch.compile would bypass the hooks.
- A cached unsteered prefix would silently leak into steered runs.

`clas_steer/sanity_gpu.py` checks on the GPU that:

- a zero vector leaves outputs token-identical;
- a real direction switches the language;
- the window run matches the fully steered run on its first tokens;
- our prompt token ids equal those of the organizers' `run_baseline.py`.

## Experimental protocol

We use the 70 public validation questions per language, split into tiers so that settings are never chosen on the questions we report:

| tier | questions | pairs | used for |
|---|---|---|---|
| S | 0-14 | one fixed pair per target | sweeps over layer, k, window |
| M | 0-49 | all pairs | decisions and the reported numbers |
| H | 50-69 | all pairs | held out for the final check |

A change is accepted only if it raises track LSS on M by at least 1.0 point and the 90% confidence interval of the gain is above zero. The CI comes from a paired bootstrap over question indices (1000 draws, `clas_steer/compare.py`); questions are the resampling unit because the hidden test set consists of new questions. Changes are tested one at a time. Re-judging identical outputs moves track LSS by about 0.9 points, so differences on S smaller than that are treated as noise.

## Results

Track LSS on the M tier (questions 0-49, all pairs). The ceiling is the same model answering a question already written in the target language, without steering.

| model | track | layer | k | window | LFS | OR | LQ | **LSS** | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| Llama-3.1-8B | T1 | 16 | 0.75 | none | 0.962 | 0.951 | 0.933 | **0.948** | 0.987 |
| Llama-3.1-8B | T2 | 16 | 1.0 | 16 | 0.910 | 0.861 | 0.840 | **0.869** | 0.953 |
| tiny-aya-global | T1 | 12 | 1.0 | none | 0.965 | 0.986 | 0.991 | **0.981** | 0.990 |
| tiny-aya-global | T2 | 12 | 1.0 | none | 0.941 | 0.976 | 0.970 | **0.962** | 0.995 |

Without steering, every answer stays in the source language (LFS 0 on every pair, both models, both tracks), so the track score is 0. These runs were not sent to the judge; the OR and LQ fields in their `scores.json` are placeholders.

**Baselines on Llama Track 2** (S tier unless marked):

| system | LSS |
|---|---|
| CLaS-Bench DiffMean (authors' vectors, layer 20, alpha 5) | 0.836 |
| the same with our FLORES means | 0.854 |
| our steering, layer 16, k 0.75, always on | 0.829 (M: 0.825) |
| our steering, layer 16, k 1.0, always on | 0.800 |
| **our steering, layer 16, k 1.0, window 16** | **0.900 (M: 0.869)** |
| prompting "Respond in X" (reference only, not allowed in the task) | 0.868 |

Our CLaS-Bench reproduction matches the paper on language forcing (mean LFS 81.3 vs 79.9 reported), and both fail on Maltese.

**Window decision (M tier).** Window 16 at k 1.0 against the best always-on setting (k 0.75): +4.40 LSS, 90% CI [+3.93, +4.88]. On S the window length forms a plateau (N = 8: 0.886, 16: 0.900, 32: 0.873), and a stronger push under the window does not help (k 1.25: 0.870).

**Llama Track 1.** Layers 16 to 20 at k 0.75 are equivalent on S (0.954 to 0.967). On M, layer 20 against layer 16 gives -0.49, CI [-0.97, +0.04], so we keep layer 16, which also has fewer repetition loops (428 vs 481 of 4500 answers). The window lowers Track 1 (0.954 to 0.930 on S): there are few loops to remove, and English as a target suffers.

**tiny-aya.** Layers 8 to 20 form a wide plateau on Track 1 and 8 to 16 on Track 2. Layer 22 breaks Arabic (es to ar fails on all 15 questions). Window variants are within noise of plain steering (Track 1 0.983 vs 0.992, Track 2 0.970 to 0.991 vs 0.982), so tiny-aya uses plain steering at layer 12.

**Per target, Llama Track 2 (M tier, LSS):**

| | cs | el | fa | mt | no | sw | th | tr | uk | vi |
|---|---|---|---|---|---|---|---|---|---|---|
| always on, k 0.75 | 0.93 | 0.89 | 0.77 | 0.40 | 0.94 | 0.45 | 0.91 | 0.90 | 0.93 | 0.98 |
| window 16, k 1.0 | 0.96 | 0.94 | 0.79 | 0.47 | 0.96 | 0.64 | 0.94 | 0.92 | 0.97 | 0.98 |
| ceiling | 0.99 | 0.98 | 0.83 | 0.75 | 1.00 | 0.95 | 1.00 | 0.99 | 1.00 | 1.00 |

All S-tier runs are listed in `results/sweeps_S.csv`. The final and decision runs at M are in `results/` with their per-output logs.

## Analysis

- **Each pair has a switching threshold.** Below a pair-specific strength the answer stays in the source language; above it, repetition loops grow with k and with depth. For example, at layer 15 de to el gives German on all 15 questions at k 0.75 and Greek on 13 of 15 at k 1.0. The threshold is stable across questions, so it is a property of the pair, and one global k always sits between under-steering some pairs and over-steering others.
- **The window resolves most of that trade-off.** A strong push gets every pair over its threshold, and stopping after 16 tokens removes the damage that accumulates late in long answers. Mixed Greek-Latin words in de to el answers fell from 94 to 16, and LQ on Greek rose from 1.29 to 1.93 (0-2 scale). Source-language leakage fell as well (13 vs 17 LID misses on S).
- **What remains on Llama Track 2** is Swahili and Maltese. We read the remaining failures by hand and found two kinds:
  - Some answers collapse into repetition within the first steered tokens ("vyvyvyvy..."), which the window cannot prevent.
  - Others repeat list items after several hundred good tokens.

  Llama is also weak in Maltese when asked natively (ceiling 0.75).
- **Some losses come from the language identifier rather than the model.** Informal Persian spelling is labelled as Dari (prs_Arab), and Chinese or Japanese answers with English terms or code fall below the 0.9 confidence bar. We measured this on FLORES text: clean Persian scores 0.97, informally spelled Persian 0.62.
- **tiny-aya is close to its ceiling on both tracks.** Its remaining errors are Swahili and Maltese (0.90 each) and Thai (0.95).

## Repository layout

```
main-system/        everything below; run all commands from inside this folder
second-approach/    the Track 1 multi-layer system, self-contained
```

Inside `main-system/` (all paths in this document are relative to it):

```
clas/  evaluate.py  evaluate_refusal.py  run_baseline.py  download_data.py   organizers' code, unmodified (MIT, LICENSE-CLaS)
clas_steer/
  steer/hooks.py        residual-stream edits and activation capture in vLLM
  steer/extract.py      per-language mean vectors
  steer/plan.py         steering config -> per-pair edits
  run_steered.py        generate a track in the task output format
  score.py              official scoring plus a per-output diagnostic log
  compare.py            paired bootstrap between two runs
  diagnostics.py        language-ID details, failure types, repetition-loop detector
  tiers.py              S / M / H question ranges and pair subsets
  vllm_env.py           builds every LLM(...) with the required flags
  sanity_gpu.py         GPU checks for the hooks
  clasbench_vectors.py  downloads the CLaS-Bench vectors for the baseline
submission/config.json  final configuration per model and track
submission/run.py       entry point for the final system
vectors/                mean vectors for the 20 task languages, both models
results/                M-tier scores and logs, S-tier sweep table
tests/                  CPU tests (hook arithmetic, window orchestration, scoring parity)
exploration/            data exploration notebook (setup, data inspection, pair workload)
```

## Running it

Requirements: one GPU with 24 GB (the steered model and the judge run in separate processes), Python 3.10 to 3.12, and access on Hugging Face to the two gated models and the gated `openlanguagedata/flores_plus` dataset.

```bash
cd main-system
pip install -r requirements.txt
export VLLM_USE_V1=0
hf auth login
python download_data.py                      # FLORES-200 sentences and validation questions -> data/

# final system: one (model, track) at a time, task output format
python submission/run.py --model meta-llama/Llama-3.1-8B-Instruct --track t2 --questions-dir data/validation --out generations
python submission/run.py --model CohereLabs/tiny-aya-global --track t1 --questions-dir data/validation --out generations
python submission/run.py --model meta-llama/Llama-3.1-8B-Instruct --track t2 --variant fallback ...   # no window

# scoring (official evaluate.py inside) and comparison
python -m clas_steer.score --gen-dir generations/Llama-3.1-8B-Instruct/t2/final
python -m clas_steer.compare --track results/Llama-3.1-8B-Instruct/t2/raw_L16+k0.75_M results/Llama-3.1-8B-Instruct/t2/raw_L16+k1.0+win16_M

# experiments
python -m clas_steer.steer.extract --model meta-llama/Llama-3.1-8B-Instruct --kind raw   # recompute vectors
python -m clas_steer.run_steered --model meta-llama/Llama-3.1-8B-Instruct --track t2 --tier S --layer 14 16 18 --k 0.75 1.0
python -m clas_steer.sanity_gpu

# CPU tests
python -m pytest tests -q
```

Add `--dry-run` to `submission/run.py` or `run_steered` to print the pairs and per-pair settings without loading a model.

## Status

For the coursework we submit Tracks 1 and 2 for both models; this repository is the final project submission. For the shared task itself we are still working on Track 3 (19 source languages into Japanese, German or Russian) and the refusal bonus track. The GPU runs for those are taking much longer than planned, so they are not included here.

## Acknowledgements

The task code in `clas/`, `evaluate.py`, `evaluate_refusal.py`, `run_baseline.py` and `download_data.py` is from the CLaS shared-task organizers (MIT license, see `LICENSE-CLaS`). The baseline vectors come from the CLaS-Bench repository (github.com/d-gurgurov/CLaS-Bench).
