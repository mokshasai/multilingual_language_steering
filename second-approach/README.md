# Multilingual Language Steering — CLaS Shared Task (SemEval 2027, Track 1)

This repository implements **training-free, inference-time cross-lingual language steering** for **Track 1 (High-Resource Steering)** of the CLaS Shared Task at SemEval 2027.

Given a user question in source language $s$, the model must answer in target language $t \neq s$ across all **90 cross-lingual pairs** (10 languages $\times$ 9 targets, 70 questions/language = **6,300 outputs per model**) **without adding any target-language instruction to the prompt**.

---

## 1. Proposed Methods

Instead of fine-tuning model weights or prompting in the target language, we extract internal language representations strictly from the **FLORES-200** training split (`data/train/*.txt`, 2,009 sentences/language, zero validation leakage) and inject pairwise steering vectors into intermediate Transformer layers during greedy decoding (`temperature=0.0`, `max_tokens=1024`):

1. **`CohereLabs/tiny-aya-global` → Residual DiffMean (`raw`, `α=3.0`, layers `18–35`)**
   - Computes unit-normalized pairwise mean differences $\mathrm{unit}(\boldsymbol{\mu}_{\ell, t} - \boldsymbol{\mu}_{\ell, s})$ from raw FLORES-200 hidden states and adds them across layers `18–35` (of `36`).
2. **`meta-llama/Llama-3.1-8B-Instruct` → Chat-Aligned Hybrid DiffMean + Linear Probe (`chat`, `α=0.85`, layers `16–23`)**
   - **Chat-aligned extraction**: Appends FLORES-200 sentences after the model's assistant generation prefix (`User: Answer.\nAssistant:`) and masks out template tokens, raising linear language-probe accuracy from `~97.8%` (`raw`) to **`~99.84%`** (`chat`).
   - **Hybrid direction & narrow-band calibration**: Blends 50% unit DiffMean + 50% unit contrastive Linear Probe ($\mathrm{unit}(\mathbf{w}_{\ell, t} - \mathbf{w}_{\ell, s})$), restricted to layers `16–23` (of `32`) because Llama's residual norms are `3–4×` smaller than `tiny-aya-global`.

---

## 2. Official Full Track 1 Results (`k=70`, 6,300 Outputs per Model)

Evaluated using `fastText` Language ID (**LFS**) and `Qwen/Qwen3-8B` (**OR** = Output Relevance, **LQ** = Language Quality, **LSS** = harmonic mean of LFS, OR, and LQ):

| Model | Method | LFS | OR | LQ | **LSS** |
|---|---|---|---|---|---|
| `CohereLabs/tiny-aya-global` | Unsteered Baseline (`none`) | `0.000` | — | — | `0.000` |
| `CohereLabs/tiny-aya-global` | **Residual DiffMean** (`diffmean_raw_a3.0`) | `0.963` | `0.974` | `0.976` | **`0.971`** |
| `meta-llama/Llama-3.1-8B-Instruct` | Unsteered Baseline (`none`) | `0.000` | — | — | `0.000` |
| `meta-llama/Llama-3.1-8B-Instruct` | **Chat Hybrid DM+Probe** (`hybrid_chat_l16-24_a0.85`) | `0.978` | `0.950` | `0.940` | **`0.956`** |
| **Two-Model Average** | — | **`0.971`** | **`0.962`** | **`0.958`** | **`0.964`** |

Full per-language breakdowns and all `k=10` ablation sweep scores (9 distinct methods across 20 configurations) are stored in `results/` and documented in [EXPERIMENTS.md](EXPERIMENTS.md).

---

## 3. Repository Structure

```text
├── README.md                                  # Project overview, methodology & results
├── EXPERIMENTS.md                             # Full CLI reproduction guide & ablation tables
├── requirements.txt                           # Python dependencies (vLLM, transformers, fastText)
├── run_track1.py                              # One-command official Track 1 runner for both models
├── extract_components.py                      # Extracts FLORES-200 raw & chat steering components
├── steer_track1.py                            # Batched vLLM inference-time steering engine (9 methods)
├── sweep_track1.py                            # Multi-method k=10 ablation sweep runner
├── fast_baseline.py                           # Batched unsteered / prompting baseline runner
├── fast_judge.py                              # Checkpointed Qwen/Qwen3-8B evaluator (OR, LQ, LSS)
├── download_data.py                           # Downloads FLORES-200 train & CLaS-Bench validation data
├── evaluate.py                                # Official LFS / OR / LQ / LSS scoring logic
├── run_baseline.py                            # Prompting baseline helper
├── clas/                                      # Language registry (HIGH/LOW pools) & JSON utilities
├── notebooks/
│   └── track1_interactive_submission.ipynb    # Self-contained Colab/Jupyter demo & evaluator
└── results/
    ├── full_track1/                           # Official k=70 scores.json & scores.md for both models
    └── k10_sweeps/                            # Judged k=10 ablation scores across tested methods
```

---

## 4. Quickstart & Reproduction

### Option A: Interactive Colab / Jupyter Notebook (Recommended for Quick Testing)
Open [notebooks/track1_interactive_submission.ipynb](notebooks/track1_interactive_submission.ipynb) in Google Colab (`T4` GPU for `tiny-aya-global`; `L4`/`A100` for `Llama-3.1-8B-Instruct`). It loads models and datasets directly from Hugging Face and lets you test live `(source -> target)` steering or run `CLaS-Bench` evaluation.

### Option B: Full Track 1 CLI Reproduction (`6,300` Outputs per Model)
```bash
# 1. Install dependencies & download Track 1 datasets
pip install -r requirements.txt scikit-learn scipy
pip install 'pyarrow==18.1.0' 'datasets==3.6.0'
hf auth login
python download_data.py --out data --langs ar de en es fr ja zh ru hi ko

# 2. Generate all 6,300 steered outputs for both models (auto-extracts components if missing)
python run_track1.py -m CohereLabs/tiny-aya-global
python run_track1.py -m meta-llama/Llama-3.1-8B-Instruct

# 3. Evaluate with fastText + Qwen/Qwen3-8B judge
python fast_judge.py --max-model-len 6144 --max-tokens 512 --max-num-seqs 24 \
  --gpu-memory-utilization 0.92 \
  --gen-dirs generations/tiny-aya-global/t1/diffmean_raw_a3.0 \
             generations/Llama-3.1-8B-Instruct/t1/hybrid_chat_l16-24_a0.85
```
