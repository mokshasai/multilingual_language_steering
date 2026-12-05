# CLaS Shared Task (SemEval 2027) — Track 1 Reproducible Procedures & Results

This document records the exact commands, hyperparameters, architectural notes, and evaluation metrics for every validated Track 1 method on both required models:
- `CohereLabs/tiny-aya-global` (`Cohere2ForCausalLM`, 36 layers, hidden size 2048)
- `meta-llama/Llama-3.1-8B-Instruct` (`LlamaForCausalLM`, 32 layers, hidden size 4096)

Track 1 evaluates 90 cross-lingual pairs across 10 high-resource languages (`ar`, `de`, `en`, `es`, `fr`, `ja`, `zh`, `ru`, `hi`, `ko`) on `CLaS-Bench` (70 parallel questions per source language = 6,300 outputs).
Primary metric: **LSS** = harmonic mean of **LFS** (fastText LID compliance), **OR** (Query Relevance via `Qwen/Qwen3-8B`), and **LQ** (Language Quality via `Qwen/Qwen3-8B`).

---

## 0. Environment & Data Setup

**Hardware used for experiments**: GCP `g2-standard-8` (1× NVIDIA L4 24 GB VRAM, 32 GB RAM, `pytorch-2-9-cu129-ubuntu-2404-nvidia-580`).

```bash
sudo apt-get update && sudo apt-get install -y python3.12-dev
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt scikit-learn scipy matplotlib
# Fix numpy==1.26.4 / pyarrow compatibility for datasets
uv pip install --python .venv/bin/python 'pyarrow==18.1.0' 'datasets==3.6.0'

hf auth login   # must have accepted access for Llama-3.1-8B-Instruct, tiny-aya-global, flores_plus
.venv/bin/python download_data.py --out data --langs ar de en es fr ja zh ru hi ko
```

---

## 1. Prompting Baselines (Reference Only — Not Permitted for Official Submission)

### `CohereLabs/tiny-aya-global` (Full Track 1, `k=70`, `max_tokens=1024`)
```bash
.venv/bin/python fast_baseline.py --track t1 --model CohereLabs/tiny-aya-global --instructions none english
.venv/bin/python evaluate.py --gen-dir generations/tiny-aya-global/t1/none --skip-judge
.venv/bin/python evaluate.py --gen-dir generations/tiny-aya-global/t1/english --skip-judge
```
- **`none` (unsteered)**: `LFS = 0.000` across all 10 target languages (`0/6300` cross-lingual outputs).
- **`english` prompting baseline**: `LFS = 0.960` (`en`: 0.995, `fr`: 0.994, `de`: 0.990, `es`: 0.990, `ru`: 0.971, `hi`: 0.968, `ko`: 0.967, `ar`: 0.949, `ja`: 0.911, `zh`: 0.867).

### `meta-llama/Llama-3.1-8B-Instruct` (Full Track 1, `k=70`, `max_tokens=1024`)
```bash
.venv/bin/python fast_baseline.py --track t1 --model meta-llama/Llama-3.1-8B-Instruct --instructions none
.venv/bin/python evaluate.py --gen-dir generations/Llama-3.1-8B-Instruct/t1/none --skip-judge
```
- **`none` (unsteered)**: `LFS = 0.000` across all 10 target languages (`0/6300` cross-lingual outputs).

---

## 2. Internal Component Extraction (FLORES-200 Training Split)

All internal steering representations are extracted strictly from `data/train/*.txt` (FLORES-200 `dev` + `devtest`, 2,009 sentences per language) with zero validation leakage:

```bash
.venv/bin/python extract_components.py -m CohereLabs/tiny-aya-global
.venv/bin/python extract_components.py -m meta-llama/Llama-3.1-8B-Instruct
```

Extracted artifacts:
- `artifacts/tiny-aya-global_t1_components.pt` (763.6 MB) — Raw probe acc ~0.971, Chat-assistant probe acc **~0.9987**.
- `artifacts/Llama-3.1-8B-Instruct_t1_components.pt` (2,401.8 MB) — Raw probe acc ~0.978, Chat-assistant probe acc **~0.9984**.

---

## 3. Steering Experiments & Verified Results

### 3.1 `CohereLabs/tiny-aya-global` — Method 1: Residual DiffMean (`raw`, `α=3.0`, layers `18–35`)
**Procedure to reproduce**:
1. Extract FLORES-200 residual stream means (`data/train/*.txt`):
   ```bash
   .venv/bin/python extract_components.py -m CohereLabs/tiny-aya-global
   ```
2. Generate Track 1 outputs using unit-normalized pairwise `mean[tgt] - mean[src]` added to layers `18..35` (`VLLM_USE_V1=0`):
   ```bash
   .venv/bin/python steer_track1.py \
     -m CohereLabs/tiny-aya-global \
     --components artifacts/tiny-aya-global_t1_components.pt \
     --method diffmean --space raw --alpha 3.0 \
     --layer-start 18 --layer-end 36 --schedule flat --phase all -k 10 \
     --out sweep_generations --tag diffmean_raw_a3.0
   ```
3. Evaluate with fastText LID + `Qwen/Qwen3-8B` judge:
   ```bash
   .venv/bin/python evaluate.py --gen-dir sweep_generations/tiny-aya-global/t1/diffmean_raw_a3.0
   ```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.941`, `OR = 0.991`, `LQ = 0.989`, **`LSS = 0.973`**
- Per-target LSS: `en` 0.998, `hi` 0.998, `fr` 0.994, `ar` 0.993, `de` 0.987, `es` 0.987, `ko` 0.985, `ja` 0.928, `ru` 0.921, `zh` 0.921.
- Key insight: `OR` (`0.991`) and `LQ` (`0.989`) are already near ceiling; the remaining headroom is purely `LFS` on `ru` (`0.800`), `zh` (`0.800`), and `ja` (`0.856`).

### 3.2 `CohereLabs/tiny-aya-global` — Method 2: Chat-Aligned DiffMean (`chat`, `α=3.5`, layers `18–35`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m CohereLabs/tiny-aya-global \
  --components artifacts/tiny-aya-global_t1_components.pt \
  --method diffmean --space chat --alpha 3.5 \
  --layer-start 18 --layer-end 36 --schedule flat --phase all -k 10 \
  --out sweep_generations --tag diffmean_chat_a3.5
.venv/bin/python evaluate.py --gen-dir sweep_generations/tiny-aya-global/t1/diffmean_chat_a3.5
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.939`, `OR = 0.981`, `LQ = 0.969`, **`LSS = 0.962`**
- Note: Improves Chinese `LFS` (`0.900` vs `0.800`), but `α=3.5` in the lower-norm `chat` residual space slightly reduces `OR`/`LQ` compared to `diffmean_raw_a3.0` (`LSS = 0.973`), and Russian `LFS` drops to `0.756`.

### 3.3 `CohereLabs/tiny-aya-global` — Method 3: Linear Probe Direction (`chat`, `α=3.5`, layers `18–35`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m CohereLabs/tiny-aya-global \
  --components artifacts/tiny-aya-global_t1_components.pt \
  --method probe --space chat --alpha 3.5 \
  --layer-start 18 --layer-end 36 --schedule flat --phase all -k 10 \
  --out sweep_generations --tag probe_chat_a3.5
.venv/bin/python evaluate.py --gen-dir sweep_generations/tiny-aya-global/t1/probe_chat_a3.5
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.941`, `OR = 0.987`, `LQ = 0.985`, **`LSS = 0.970`**
- Key insight: Discriminative probe direction dramatically improves Russian (`LFS = 0.956`, `LSS = 0.972`) and Japanese (`LSS = 0.951`), while Chinese lags (`LFS = 0.733`).

### 3.4 `CohereLabs/tiny-aya-global` — Method 4: Hybrid DiffMean + Probe (`chat`, `α=4.2`, bell layers `16–35`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m CohereLabs/tiny-aya-global \
  --components artifacts/tiny-aya-global_t1_components.pt \
  --method hybrid_probe_dm --space chat --alpha 4.2 \
  --layer-start 16 --layer-end 36 --schedule bell --phase all -k 10 \
  --out sweep_generations --tag hybrid_chat_a4.2_bell
.venv/bin/python evaluate.py --gen-dir sweep_generations/tiny-aya-global/t1/hybrid_chat_a4.2_bell
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.943`, `OR = 0.988`, `LQ = 0.984`, **`LSS = 0.971`**
- Per-target LSS: `en` 1.000, `de` 0.996, `ar` 0.993, `hi` 0.993, `fr` 0.991, `ko` 0.962, `ja` 0.955, `ru` 0.954, `es` 0.941, `zh` 0.917.
- Key insight: Achieves the highest `LFS` (`0.943`) across all tested `tiny-aya-global` configs, with `en=1.000` LSS and balanced `ru`/`ja` performance.

### 3.5 `CohereLabs/tiny-aya-global` — Method 5: Phase-Selective Hybrid + Soft Source Ablation (`decode_last`, `chat`, `α=4.0`, `β=0.3`, bell layers `16–35`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m CohereLabs/tiny-aya-global \
  --components artifacts/tiny-aya-global_t1_components.pt \
  --method hybrid_probe_dm --space chat --alpha 4.0 --ablate-beta 0.3 \
  --layer-start 16 --layer-end 36 --schedule bell --phase decode_last -k 10 \
  --out sweep_generations --tag hybrid_chat_a4.0_dec_b0.3
.venv/bin/python evaluate.py --gen-dir sweep_generations/tiny-aya-global/t1/hybrid_chat_a4.0_dec_b0.3
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.938`, **`OR = 0.990`**, **`LQ = 0.985`**, **`LSS = 0.970`**
- Key insight: Keeping the input question's prefill tokens unperturbed (`--phase decode_last`) and softly ablating excess source-language projection (`β=0.3`) recovers `OR` (`0.990` vs `0.988`) and `LQ` (`0.985`), reaching `OR=1.000, LQ=1.000` on Chinese and `OR=1.000` on Russian.

### 3.6 `meta-llama/Llama-3.1-8B-Instruct` — Method 1: Chat-Aligned Narrow-Band DiffMean (`chat`, `α=0.8`, layers `16–23`)
**Procedure to reproduce**:
1. Extract FLORES-200 chat-assistant residual means (`data/train/*.txt`):
   ```bash
   .venv/bin/python extract_components.py -m meta-llama/Llama-3.1-8B-Instruct
   ```
2. Steer layers `16..23` (`L=32`) with unit-normalized `mean_chat[tgt] - mean_chat[src]` (`α=0.8`):
   ```bash
   .venv/bin/python steer_track1.py \
     -m meta-llama/Llama-3.1-8B-Instruct \
     --components artifacts/Llama-3.1-8B-Instruct_t1_components.pt \
     --method diffmean --space chat --alpha 0.8 \
     --layer-start 16 --layer-end 24 --schedule flat --phase all -k 10 \
     --out sweep_generations --tag diffmean_chat_l16-24_a0.8
   .venv/bin/python evaluate.py --gen-dir sweep_generations/Llama-3.1-8B-Instruct/t1/diffmean_chat_l16-24_a0.8
   ```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.969`, `OR = 0.968`, `LQ = 0.947`, **`LSS = 0.961`**
- Per-target LSS: `en` 1.000, `fr` 0.996, `es` 0.989, `de` 0.974, `ru` 0.966, `zh` 0.957, `ko` 0.941, `hi` 0.939, `ja` 0.926, `ar` 0.910.
- Key insight: Narrow-band (`16–23`) calibration avoids over-steering artifacts (`α=1.8` over 17 layers collapsed to `LFS=0.503`), and chat-assistant alignment lifts `LFS` to `0.969` (vs `0.850` for single-layer `l20_a5.0`). Remaining headroom is `LQ` on `ar` (`0.844`), `hi` (`0.894`), and `ko` (`0.894`).

### 3.7 `meta-llama/Llama-3.1-8B-Instruct` — Method 2: Hybrid DiffMean + Probe (`raw`, `α=1.0`, layers `16–23`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m meta-llama/Llama-3.1-8B-Instruct \
  --components artifacts/Llama-3.1-8B-Instruct_t1_components.pt \
  --method hybrid_probe_dm --space raw --alpha 1.0 \
  --layer-start 16 --layer-end 24 --schedule flat --phase all -k 10 \
  --out sweep_generations --tag hybrid_raw_l16-24_a1.0
.venv/bin/python evaluate.py --gen-dir sweep_generations/Llama-3.1-8B-Instruct/t1/hybrid_raw_l16-24_a1.0
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.958`, `OR = 0.967`, `LQ = 0.938`, **`LSS = 0.954`** (`ru` 0.979, `de` 0.994, `es` 0.987).

### 3.8 `meta-llama/Llama-3.1-8B-Instruct` — Method 3 & 4: Chat Probe (`LSS = 0.954`) vs Narrow-Band Raw DiffMean (`LSS = 0.929`)
- **`probe_chat_l16-24_a0.8`** (`--method probe --space chat --alpha 0.8 --layer-start 16 --layer-end 24`):
  - `LFS = 0.948`, **`OR = 0.974`** (highest relevance among Llama methods), `LQ = 0.940`, **`LSS = 0.954`**
- **`diffmean_raw_l16-24_a1.0`** (`--method diffmean --space raw --alpha 1.0 --layer-start 16 --layer-end 24`):
  - `LFS = 0.931`, `OR = 0.947`, `LQ = 0.911`, **`LSS = 0.929`** (Arabic drops to `OR=0.794, LQ=0.694`, Hindi to `LQ=0.826`, proving that chat-assistant alignment adds `+0.032 LSS` over raw FLORES DiffMean on Llama-3.1-8B-Instruct).

### 3.9 `meta-llama/Llama-3.1-8B-Instruct` — Method 5 (Champion): Hybrid Chat-Aligned DiffMean + Probe (`chat`, `α=0.85`, layers `16–23`)
**Procedure to reproduce**:
```bash
.venv/bin/python steer_track1.py \
  -m meta-llama/Llama-3.1-8B-Instruct \
  --components artifacts/Llama-3.1-8B-Instruct_t1_components.pt \
  --method hybrid_probe_dm --space chat --alpha 0.85 \
  --layer-start 16 --layer-end 24 --schedule flat --phase all -k 10 \
  --out sweep_generations --tag hybrid_chat_l16-24_a0.85
.venv/bin/python evaluate.py --gen-dir sweep_generations/Llama-3.1-8B-Instruct/t1/hybrid_chat_l16-24_a0.85
```
**Validated Scores (`k=10`, 90 pairs = 900 outputs, `Qwen/Qwen3-8B` judge)**:
- **Overall**: `LFS = 0.964`, `OR = 0.971`, **`LQ = 0.966`**, **`LSS = 0.967`** (highest overall LSS on Llama-3.1-8B-Instruct)
- Per-target LSS: `en` 1.000, `es` 0.985, `fr` 0.985, `ru` 0.983, `de` 0.981, `hi` 0.970, `ko` 0.965, `zh` 0.951, `ar` 0.921, `ja` 0.919.
- Ablation note: `diffmean_chat_l15-25_bell_dec` (`--phase decode_last`) scored `LFS = 0.930, OR = 0.963, LQ = 0.866, LSS = 0.918` on Llama, confirming that steering prefill+decode together is critical on Llama-3.1-8B-Instruct for high language quality.

---

## 4. Official Full Track 1 Evaluation (`k=70`, All 6,300 Outputs per Model)

All full Track 1 runs use deterministic greedy decoding (`temperature=0.0`, `max_tokens=1024`) across all 90 cross-lingual pairs × 70 validation prompts = **6,300 outputs per model** (`12,600` `Qwen/Qwen3-8B` judge calls per model).

### 4.1 Reproducible End-to-End Runner (`run_track1.py`)
```bash
.venv/bin/python run_track1.py -m CohereLabs/tiny-aya-global
.venv/bin/python fast_judge.py --max-model-len 6144 --max-tokens 512 --max-num-seqs 24 --gpu-memory-utilization 0.92 --gen-dirs generations/tiny-aya-global/t1/diffmean_raw_a3.0

.venv/bin/python run_track1.py -m meta-llama/Llama-3.1-8B-Instruct
.venv/bin/python fast_judge.py --max-model-len 6144 --max-tokens 512 --max-num-seqs 24 --gpu-memory-utilization 0.92 --gen-dirs generations/Llama-3.1-8B-Instruct/t1/hybrid_chat_l16-24_a0.85
```
*(Note: `--max-model-len 6144` on the judge is required for full `k=70` because a handful of `1024`-token generated responses produce judge prompts exceeding `3072` tokens.)*

### 4.2 `CohereLabs/tiny-aya-global` Full Track 1 Results (`diffmean_raw_a3.0`)
- **Preset**: `--method diffmean --space raw --alpha 3.0 --layer-start 18 --layer-end 36 --schedule flat --phase all --max-tokens 1024`
- **Overall (`6,300` outputs)**: **`LFS = 0.963`**, **`OR = 0.974`**, **`LQ = 0.976`**, **`LSS = 0.971`**

| Scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **Overall (90 pairs / 6,300)** | **0.963** | **0.974** | **0.976** | **0.971** |
| → English (`en`) | 1.000 | 0.997 | 0.998 | 0.998 |
| → German (`de`) | 1.000 | 0.987 | 0.996 | 0.994 |
| → French (`fr`) | 0.995 | 0.993 | 0.990 | 0.993 |
| → Arabic (`ar`) | 0.994 | 0.978 | 0.985 | 0.985 |
| → Spanish (`es`) | 0.970 | 0.979 | 0.975 | 0.975 |
| → Hindi (`hi`) | 0.970 | 0.961 | 0.967 | 0.966 |
| → Chinese (`zh`) | 0.921 | 0.983 | 0.984 | 0.961 |
| → Japanese (`ja`) | 0.946 | 0.952 | 0.960 | 0.953 |
| → Korean (`ko`) | 0.986 | 0.928 | 0.926 | 0.946 |
| → Russian (`ru`) | 0.848 | 0.987 | 0.984 | 0.935 |

### 4.3 `meta-llama/Llama-3.1-8B-Instruct` Full Track 1 Results (`hybrid_chat_l16-24_a0.85`)
- **Preset**: `--method hybrid_probe_dm --space chat --alpha 0.85 --layer-start 16 --layer-end 24 --schedule flat --phase all --max-tokens 1024`
- **Overall (`6,300` outputs)**: **`LFS = 0.978`**, **`OR = 0.950`**, **`LQ = 0.940`**, **`LSS = 0.956`**

| Scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **Overall (90 pairs / 6,300)** | **0.978** | **0.950** | **0.940** | **0.956** |
| → English (`en`) | 1.000 | 0.998 | 0.998 | 0.999 |
| → French (`fr`) | 0.992 | 0.988 | 0.986 | 0.989 |
| → Russian (`ru`) | 0.992 | 0.965 | 0.967 | 0.974 |
| → Chinese (`zh`) | 0.949 | 0.986 | 0.982 | 0.972 |
| → German (`de`) | 0.979 | 0.963 | 0.971 | 0.971 |
| → Spanish (`es`) | 0.981 | 0.965 | 0.967 | 0.971 |
| → Korean (`ko`) | 0.998 | 0.913 | 0.884 | 0.929 |
| → Japanese (`ja`) | 0.946 | 0.935 | 0.904 | 0.928 |
| → Hindi (`hi`) | 0.949 | 0.919 | 0.908 | 0.925 |
| → Arabic (`ar`) | 0.989 | 0.863 | 0.840 | 0.893 |

---

## 5. Final Track 1 Submission Deliverables & Verification

All required Track 1 outputs (`90` cross-lingual `*_to_*.json` files × `70` deterministic greedy responses, `max_tokens=1024`) are verified locally:
- `generations/tiny-aya-global/t1/diffmean_raw_a3.0/` — **`LSS = 0.971`** (`LFS=0.963, OR=0.974, LQ=0.976`)
- `generations/Llama-3.1-8B-Instruct/t1/hybrid_chat_l16-24_a0.85/` — **`LSS = 0.956`** (`LFS=0.978, OR=0.950, LQ=0.940`)
- Average across both required Track 1 models: **`LSS = 0.964`** (`0.971` and `0.956`).









