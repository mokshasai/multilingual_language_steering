#!/usr/bin/env python3
"""Extract Track 1 language-steering components from FLORES-200 training sentences.

Computes in one GPU pass per mode:
  1. DiffMean (raw FLORES-200 residual stream means + layer norms)
  2. Chat-aligned DiffMean (residual stream means over assistant-turn tokens)
  3. Shrinkage-LDA / Whitened DiffMean (within-class covariance regularized directions)
  4. One-vs-Rest Linear Probes (GPU logistic regression per layer & language)
  5. PCA subspaces (top-k principal components per language & layer)
  6. LAPE MLP neuron statistics (act_fn(gate_proj(x)) > 0 counts & means)
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from clas import languages as L
from clas.io_utils import read_lines


def get_mlp_act_fn(model):
    """Return the activation function module used by MLP gate_proj."""
    return model.model.layers[0].mlp.act_fn


def tokenize_raw(tokenizer, sentences: list[str], max_len: int = 256) -> list[dict]:
    """Tokenize sentences as plain text batches."""
    batches = []
    bs = 32
    for i in range(0, len(sentences), bs):
        enc = tokenizer(
            sentences[i : i + bs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        batches.append((enc["input_ids"], enc["attention_mask"], enc["attention_mask"].bool()))
    return batches


def tokenize_chat_assistant(tokenizer, sentences: list[str], max_len: int = 220) -> list[dict]:
    """Tokenize sentences appended to the model's assistant generation prefix."""
    prefix_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Answer."}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if not isinstance(prefix_ids, list):
        prefix_ids = prefix_ids["input_ids"]
    prefix_len = len(prefix_ids)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    enc = tokenizer(sentences, add_special_tokens=False, truncation=True, max_length=max_len)
    sent_id_lists = enc["input_ids"]

    batches = []
    bs = 16
    prefix_t = torch.tensor(prefix_ids, dtype=torch.long)
    for i in range(0, len(sent_id_lists), bs):
        chunk = sent_id_lists[i : i + bs]
        maxlen = prefix_len + max(len(x) for x in chunk)
        input_ids = torch.full((len(chunk), maxlen), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        tok_mask = torch.zeros((len(chunk), maxlen), dtype=torch.bool)
        for r, s_ids in enumerate(chunk):
            tot = prefix_len + len(s_ids)
            input_ids[r, :prefix_len] = prefix_t
            if s_ids:
                input_ids[r, prefix_len:tot] = torch.tensor(s_ids, dtype=torch.long)
                tok_mask[r, prefix_len:tot] = True
            attn_mask[r, :tot] = 1
        batches.append((input_ids, attn_mask, tok_mask))
    return batches


@torch.no_grad()
def collect_stats(
    model,
    tokenizer,
    langs: list[str],
    data_dir: Path,
    max_sents: int = 2009,
    max_tokens_sample: int = 8000,
    mode: str = "raw",
    collect_lape: bool = True,
):
    """Run forward passes over FLORES-200 and accumulate per-layer stats and sampled tokens."""
    device = next(model.parameters()).device
    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    inter_size = model.config.intermediate_size
    act_fn = get_mlp_act_fn(model)

    mean_acts = torch.zeros(len(langs), num_layers, hidden_size, dtype=torch.float64)
    mean_norms = torch.zeros(num_layers, dtype=torch.float64)
    total_toks_all = 0

    over_zero = torch.zeros(len(langs), num_layers, inter_size, dtype=torch.int64) if collect_lape else None
    mlp_sum = torch.zeros(len(langs), num_layers, inter_size, dtype=torch.float64) if collect_lape else None
    tok_counts = torch.zeros(len(langs), dtype=torch.int64)

    # Keep per-language LAPE accumulators on GPU to avoid per-batch CPU syncs
    lang_over_zero = torch.zeros(num_layers, inter_size, dtype=torch.int32, device=device) if collect_lape else None
    lang_mlp_sum = torch.zeros(num_layers, inter_size, dtype=torch.float32, device=device) if collect_lape else None

    # Deterministic token sample per (lang, layer) on CPU fp16 for LDA / Probe / PCA
    sampled_acts = [[[] for _ in range(num_layers)] for _ in range(len(langs))]

    # Register lightweight MLP gate hooks if LAPE requested
    hook_state = {"mask": None}
    handles = []
    if collect_lape:
        def make_mlp_hook(layer_idx: int):
            def hook(module, inp):
                x = inp[0]  # [B, T, D]
                m = hook_state["mask"]  # [B, T] bool on GPU
                flat_x = x[m]  # [N_tok, D]
                if flat_x.numel() == 0:
                    return
                gated = act_fn(module.gate_proj(flat_x))
                lang_over_zero[layer_idx] += (gated > 0).sum(dim=0, dtype=torch.int32)
                lang_mlp_sum[layer_idx] += gated.float().sum(dim=0)
            return hook

        for l_idx, layer in enumerate(model.model.layers):
            handles.append(layer.mlp.register_forward_pre_hook(make_mlp_hook(l_idx)))

    try:
        for li, lang in enumerate(langs):
            sents = read_lines(data_dir / f"{lang}.txt", k=max_sents)
            batches = (
                tokenize_raw(tokenizer, sents)
                if mode == "raw"
                else tokenize_chat_assistant(tokenizer, sents)
            )
            layer_sums = torch.zeros(num_layers, hidden_size, dtype=torch.float64, device=device)
            layer_norm_sums = torch.zeros(num_layers, dtype=torch.float64, device=device)
            if collect_lape:
                lang_over_zero.zero_()
                lang_mlp_sum.zero_()
            lang_toks = 0
            collected = 0
            gen = torch.Generator().manual_seed(42 + li)

            for input_ids, attn_mask, tok_mask in batches:
                input_ids = input_ids.to(device)
                attn_mask = attn_mask.to(device)
                tok_mask_gpu = tok_mask.to(device)
                hook_state["mask"] = tok_mask_gpu

                out = model.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    output_hidden_states=True,
                    use_cache=False,
                )
                n_tok = int(tok_mask_gpu.sum().item())
                if n_tok == 0:
                    continue
                lang_toks += n_tok
                total_toks_all += n_tok

                # Sample up to max_tokens_sample tokens uniformly across batches
                take = min(n_tok, max(1, (max_tokens_sample * n_tok) // 50000 + 8))
                idx = torch.randperm(n_tok, generator=gen)[:take]

                # hidden_states[0] is embeddings; hidden_states[1..L] are layer outputs
                for l_idx in range(num_layers):
                    hs = out.hidden_states[l_idx + 1][tok_mask_gpu].float()  # [n_tok, D]
                    layer_sums[l_idx] += hs.sum(dim=0).double()
                    layer_norm_sums[l_idx] += hs.norm(dim=-1).sum().double()
                    if collected < max_tokens_sample:
                        sampled_acts[li][l_idx].append(hs[idx].half().cpu())
                collected += len(idx)

            mean_acts[li] = (layer_sums / max(1, lang_toks)).cpu()
            mean_norms += layer_norm_sums.cpu()
            tok_counts[li] = lang_toks
            if collect_lape:
                over_zero[li] = lang_over_zero.long().cpu()
                mlp_sum[li] = lang_mlp_sum.double().cpu()
            print(f"[{mode}] {lang}: {len(sents)} sents, {lang_toks:,} tokens", flush=True)
    finally:
        for h in handles:
            h.remove()

    mean_norms = mean_norms / max(1, total_toks_all)
    # Concatenate sampled activations per (lang, layer)
    samples = []
    for li in range(len(langs)):
        per_layer = []
        for l_idx in range(num_layers):
            cat = torch.cat(sampled_acts[li][l_idx], dim=0)[:max_tokens_sample]
            per_layer.append(cat)
        samples.append(per_layer)

    return {
        "mean_acts": mean_acts.float(),
        "mean_norms": mean_norms.float(),
        "tok_counts": tok_counts,
        "over_zero": over_zero,
        "mlp_mean": (mlp_sum / tok_counts.view(-1, 1, 1).clamp(min=1)).float() if collect_lape else None,
        "samples": samples,
    }


def compute_lda_and_probes_and_pca(
    langs: list[str],
    mean_acts: torch.Tensor,
    samples: list[list[torch.Tensor]],
    device: torch.device,
    shrinkage: float = 0.05,
    pca_k: int = 16,
):
    """Compute Shrinkage-LDA precision matrices, one-vs-rest linear probes, and PCA subspaces."""
    n_langs, num_layers, d = mean_acts.shape
    lda_ovr = torch.zeros(n_langs, num_layers, d, dtype=torch.float32)
    probes = torch.zeros(n_langs, num_layers, d, dtype=torch.float32)
    pca_dirs = torch.zeros(n_langs, num_layers, pca_k, d, dtype=torch.float32)
    inv_covs = torch.zeros(num_layers, d, d, dtype=torch.float16)

    for l_idx in range(num_layers):
        xs = []
        ys = []
        centered_chunks = []
        for li in range(n_langs):
            x_li = samples[li][l_idx].to(device=device, dtype=torch.float32)
            xs.append(x_li)
            ys.append(torch.full((x_li.size(0),), li, dtype=torch.long, device=device))
            c_li = x_li - mean_acts[li, l_idx].to(device)
            centered_chunks.append(c_li)

            # Per-language PCA (top-k eigenvectors of centered activations)
            _, _, v_t = torch.linalg.svd(c_li[:4096], full_matrices=False)
            pca_dirs[li, l_idx] = v_t[:pca_k].cpu()

        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        C = torch.cat(centered_chunks, dim=0)

        # Within-class covariance with shrinkage: S_W + reg * I
        cov = (C.T @ C) / max(1, C.size(0) - n_langs)
        diag_mean = cov.diag().mean()
        reg_cov = (1.0 - shrinkage) * cov + shrinkage * diag_mean * torch.eye(d, device=device)
        inv_cov = torch.linalg.inv(reg_cov)
        inv_covs[l_idx] = inv_cov.half().cpu()

        # One-vs-rest LDA direction: inv_cov @ (mu_t - mu_others)
        mu_l = mean_acts[:, l_idx].to(device)  # [n_langs, d]
        for li in range(n_langs):
            mu_other = (mu_l.sum(dim=0) - mu_l[li]) / (n_langs - 1)
            w_lda = inv_cov @ (mu_l[li] - mu_other)
            lda_ovr[li, l_idx] = (w_lda / (w_lda.norm() + 1e-8)).cpu()

        # Multi-class / One-vs-Rest Linear Probes via fast GPU AdamW
        # Standardize features slightly using global std for stable optimization
        x_mean = X.mean(dim=0, keepdim=True)
        x_std = X.std(dim=0, keepdim=True).clamp(min=1e-4)
        Xn = (X - x_mean) / x_std

        W = torch.zeros(n_langs, d, device=device, requires_grad=True)
        b = torch.zeros(n_langs, device=device, requires_grad=True)
        opt = torch.optim.AdamW([W, b], lr=5e-2, weight_decay=1e-2)
        for _ in range(120):
            opt.zero_grad()
            logits = Xn @ W.T + b  # [N, n_langs]
            loss = F.cross_entropy(logits, Y)
            loss.backward()
            opt.step()

        with torch.no_grad():
            # Unscale weights back to original activation space
            W_orig = W / x_std
            W_norm = W_orig / (W_orig.norm(dim=-1, keepdim=True) + 1e-8)
            probes[:, l_idx] = W_norm.cpu()
            acc = (logits.argmax(dim=-1) == Y).float().mean().item()
        if l_idx % 6 == 0 or l_idx == num_layers - 1:
            print(f"  layer {l_idx:2d}: probe multiclass acc = {acc:.4f}")

    return lda_ovr, probes, pca_dirs, inv_covs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/train"))
    p.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--max-sents", type=int, default=2009)
    p.add_argument("--max-tokens-sample", type=int, default=2000)
    args = p.parse_args()

    langs = L.HIGH  # Track 1: 10 high-resource languages
    model_short = args.model.split("/")[-1]
    out_path = args.out_dir / f"{model_short}_t1_components.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} on CUDA in bfloat16...")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()
    device = next(model.parameters()).device

    raw = collect_stats(
        model, tokenizer, langs, args.data_dir,
        max_sents=args.max_sents, max_tokens_sample=args.max_tokens_sample,
        mode="raw", collect_lape=True,
    )
    chat = collect_stats(
        model, tokenizer, langs, args.data_dir,
        max_sents=args.max_sents, max_tokens_sample=args.max_tokens_sample,
        mode="chat", collect_lape=False,
    )

    num_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size
    inter_size = model.config.intermediate_size
    del model
    torch.cuda.empty_cache()

    print("Computing LDA, Probes, and PCA on raw activations...")
    raw_lda, raw_probes, raw_pca, raw_inv_cov = compute_lda_and_probes_and_pca(
        langs, raw["mean_acts"], raw["samples"], device
    )
    print("Computing LDA, Probes, and PCA on chat-assistant activations...")
    chat_lda, chat_probes, chat_pca, chat_inv_cov = compute_lda_and_probes_and_pca(
        langs, chat["mean_acts"], chat["samples"], device
    )

    payload = {
        "model": args.model,
        "langs": langs,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "raw": {
            "mean_acts": raw["mean_acts"],
            "mean_norms": raw["mean_norms"],
            "tok_counts": raw["tok_counts"],
            "over_zero": raw["over_zero"],
            "mlp_mean": raw["mlp_mean"],
            "lda_ovr": raw_lda,
            "probes": raw_probes,
            "pca": raw_pca,
            "inv_cov": raw_inv_cov,
        },
        "chat": {
            "mean_acts": chat["mean_acts"],
            "mean_norms": chat["mean_norms"],
            "tok_counts": chat["tok_counts"],
            "lda_ovr": chat_lda,
            "probes": chat_probes,
            "pca": chat_pca,
            "inv_cov": chat_inv_cov,
        },
    }
    torch.save(payload, out_path)
    print(f"Saved all Track 1 components -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
