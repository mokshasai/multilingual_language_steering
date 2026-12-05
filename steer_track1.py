#!/usr/bin/env python3
"""Fast single-batch internal steering runner for CLaS Track 1.

Uses vLLM V0 ModelRunner.execute_model request-to-token routing so all 90
Track 1 language pairs (up to 6,300 prompts) run in a SINGLE continuous batch.

Supports multiple internal intervention methods (no target-language prompts):
  - diffmean       : Residual DiffMean (target - source)
  - diffmean_ovr   : One-vs-Rest Residual DiffMean (target - mean(others))
  - lda_pair       : Whitened / Shrinkage-LDA pairwise DiffMean
  - lda_ovr        : One-vs-Rest Shrinkage-LDA direction
  - probe          : Contrastive Linear Probe direction (probe[tgt] - probe[src])
  - probe_ovr      : One-vs-Rest Linear Probe direction
  - pca_subspace   : Source-PCA top-k ablation + target DiffMean steering
  - norm_steer     : Norm-proportional whitened contrastive + source ablation
  - lape           : Language-specific MLP neuron boosting/suppression (LAPE)
"""

import os

os.environ.setdefault("VLLM_USE_V1", "0")

import argparse
from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from clas import languages as L
from clas.io_utils import load_questions, write_json


def get_model_runner(llm):
    return llm.llm_engine.model_executor.driver_worker.model_runner


def get_layers(llm):
    m = get_model_runner(llm).model
    if hasattr(m, "model") and hasattr(m.model, "layers"):
        return m.model.layers
    if hasattr(m, "language_model") and hasattr(m.language_model, "model"):
        return m.language_model.model.layers
    raise RuntimeError("Unsupported vLLM model hierarchy for layer hooks.")


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / (v.norm(dim=-1, keepdim=True) + 1e-8)


def build_layer_weights(num_layers: int, start: int, end: int, schedule: str = "flat") -> torch.Tensor:
    w = torch.zeros(num_layers, dtype=torch.float32)
    span = max(1, end - start)
    for l_idx in range(start, end):
        pos = (l_idx - start) / max(1, span - 1) if span > 1 else 0.5
        if schedule == "flat":
            w[l_idx] = 1.0
        elif schedule == "bell":
            w[l_idx] = float(torch.sin(torch.tensor(pos * 3.14159265)) * 0.7 + 0.3)
        elif schedule == "ramp":
            w[l_idx] = 0.4 + 0.6 * pos
        elif schedule == "late_bell":
            w[l_idx] = float(torch.sin(torch.tensor(pos * 3.14159265)) ** 0.5)
    return w


def compute_pair_tensors(
    method: str,
    space: str,
    comp: dict,
    pairs: list,
    lang_to_idx: dict,
    alpha: float,
    layer_start: int,
    layer_end: int,
    schedule: str,
    ablate_beta: float,
    pca_k: int = 1,
):
    """Build [num_layers, num_pairs, hidden_size] steering and ablation tensors."""
    num_layers = comp["num_layers"]
    hidden_size = comp["hidden_size"]
    n_pairs = len(pairs)
    data = comp[space]
    means = data["mean_acts"]  # [n_langs, L, D]
    norms = data["mean_norms"]  # [L]
    weights = build_layer_weights(num_layers, layer_start, layer_end, schedule)

    add_all = torch.zeros(num_layers, n_pairs, hidden_size, dtype=torch.float32)
    ablate_all = None
    if ablate_beta > 0 and method in ("norm_steer", "pca_subspace", "diffmean", "lda_pair", "hybrid_probe_dm"):
        ablate_all = torch.zeros(num_layers, n_pairs, hidden_size, dtype=torch.float32)

    inv_cov = data["inv_cov"].float() if method in ("lda_pair", "norm_steer") else None

    for p_idx, (src, tgt) in enumerate(pairs):
        s_i, t_i = lang_to_idx[src], lang_to_idx[tgt]
        if method == "diffmean":
            dirs = unit(means[t_i] - means[s_i])
        elif method == "diffmean_ovr":
            other = (means.sum(dim=0) - means[t_i]) / (means.size(0) - 1)
            dirs = unit(means[t_i] - other)
        elif method == "lda_pair":
            diff = means[t_i] - means[s_i]
            dirs = unit(torch.bmm(inv_cov, diff.unsqueeze(-1)).squeeze(-1))
        elif method == "lda_ovr":
            dirs = unit(data["lda_ovr"][t_i])
        elif method == "probe":
            dirs = unit(data["probes"][t_i] - data["probes"][s_i])
        elif method == "probe_ovr":
            dirs = unit(data["probes"][t_i])
        elif method == "hybrid_probe_dm":
            dm_dir = unit(means[t_i] - means[s_i])
            pr_dir = unit(data["probes"][t_i] - data["probes"][s_i])
            dirs = unit(0.5 * dm_dir + 0.5 * pr_dir)
        elif method == "norm_steer":
            diff = means[t_i] - means[s_i]
            dirs = unit(torch.bmm(inv_cov, diff.unsqueeze(-1)).squeeze(-1))
            # Scale proportionally to layer residual norm
            dirs = dirs * norms.unsqueeze(-1)
        elif method == "pca_subspace":
            dirs = unit(means[t_i] - means[s_i])
        else:
            raise ValueError(f"Unknown vector method: {method}")

        add_all[:, p_idx, :] = dirs * (alpha * weights).unsqueeze(-1)

        if ablate_all is not None:
            if method == "pca_subspace":
                ablate_all[:, p_idx, :] = unit(data["pca"][s_i, :, 0, :])
            else:
                s_other = (means.sum(dim=0) - means[s_i]) / (means.size(0) - 1)
                ablate_all[:, p_idx, :] = unit(means[s_i] - s_other)

    return add_all, ablate_all


def compute_lape_masks(raw_data: dict, top_rate: float = 0.02, filter_rate: float = 0.95, bar_ratio: float = 0.95):
    """Identify language-specific MLP neuron indices and boost values via LAPE."""
    over_zero = raw_data["over_zero"].float()
    n = raw_data["tok_counts"].float().view(-1, 1, 1)
    probs = (over_zero / n.clamp(min=1)).permute(1, 2, 0)
    normed = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    log_p = torch.where(normed > 0, normed.log(), torch.zeros_like(normed))
    entropy = -(normed * log_p).sum(dim=-1)

    flat_p = probs.flatten()
    thresh1 = flat_p.kthvalue(max(1, round(flat_p.numel() * filter_rate))).values
    entropy[(probs > thresh1).sum(dim=-1) == 0] = float("inf")

    k = max(1, round(entropy.numel() * top_rate))
    _, top_idx = (-entropy.flatten()).topk(k)
    r_idx = top_idx // entropy.size(1)
    c_idx = top_idx % entropy.size(1)
    sel_probs = probs[r_idx, c_idx].T

    act_bar = flat_p.kthvalue(max(1, round(flat_p.numel() * bar_ratio))).values
    lang_idx, neuron_pos = torch.where(sel_probs > act_bar)

    n_langs, num_layers, _ = over_zero.shape
    mlp_mean = raw_data["mlp_mean"]
    masks = [[torch.empty(0, dtype=torch.long) for _ in range(num_layers)] for _ in range(n_langs)]
    boosts = [[torch.empty(0, dtype=torch.float32) for _ in range(num_layers)] for _ in range(n_langs)]

    by_lang = [[] for _ in range(n_langs)]
    for li, pos in zip(lang_idx.tolist(), neuron_pos.tolist()):
        by_lang[li].append((int(r_idx[pos]), int(c_idx[pos])))

    for li in range(n_langs):
        per_layer = [[] for _ in range(num_layers)]
        for l_i, h_i in sorted(by_lang[li]):
            per_layer[l_i].append(h_i)
        other_mask = torch.ones(n_langs, dtype=torch.bool)
        other_mask[li] = False
        for l_i, hs in enumerate(per_layer):
            if hs:
                idx_t = torch.tensor(hs, dtype=torch.long)
                masks[li][l_i] = idx_t
                tgt_m = mlp_mean[li, l_i, idx_t]
                oth_m = mlp_mean[other_mask, l_i][:, idx_t].mean(dim=0)
                boosts[li][l_i] = tgt_m - oth_m
    return masks, boosts


def run_batched_vector_steering(
    llm,
    pairs: list,
    questions: dict,
    add_all: torch.Tensor,
    ablate_all: torch.Tensor,
    ablate_beta: float,
    layer_range,
    is_split_residual: bool,
    params,
    phase: str = "all",
):
    """Run ALL 90 pairs in ONE llm.chat() call using per-token request routing."""
    runner = get_model_runner(llm)
    layers = get_layers(llm)

    # Build flat list of prompts and map each prompt index -> pair index
    msgs = []
    meta = []
    req_to_pair = {}
    base_req_id = next(llm.request_counter) + 1
    cur_idx = 0
    for p_idx, (src, tgt) in enumerate(pairs):
        for j, q in enumerate(questions[src]):
            msgs.append([{"role": "user", "content": q}])
            meta.append((src, tgt, j, q))
            req_to_pair[str(base_req_id + cur_idx)] = p_idx
            cur_idx += 1

    state = {"tok_pair_ids": None, "tok_steer_mask": None}
    orig_execute = runner.execute_model

    def wrapped_execute(self, model_input, *a, **kw):
        tok_pairs = []
        tok_mask = []
        for req_id, q_len in zip(model_input.request_ids_to_seq_ids.keys(), model_input.query_lens):
            p_idx = req_to_pair[req_id]
            tok_pairs.extend([p_idx] * q_len)
            if phase == "decode_last" and q_len > 1:
                tok_mask.extend([0.0] * (q_len - 1) + [1.0])
            else:
                tok_mask.extend([1.0] * q_len)
        n_tok = model_input.input_tokens.shape[0]
        assert len(tok_pairs) == n_tok, f"Token mismatch: {len(tok_pairs)} vs {n_tok}"
        state["tok_pair_ids"] = torch.tensor(tok_pairs, dtype=torch.long, device=self.device)
        if phase == "decode_last":
            state["tok_steer_mask"] = torch.tensor(tok_mask, dtype=torch.bfloat16, device=self.device).unsqueeze(-1)
        else:
            state["tok_steer_mask"] = None
        return orig_execute(model_input, *a, **kw)

    runner.execute_model = MethodType(wrapped_execute, runner)

    originals = []
    for l_idx in layer_range:
        layer = layers[l_idx]
        originals.append((l_idx, layer.forward))
        layer._orig_forward = layer.forward

        add_tbl = add_all[l_idx].to(device="cuda", dtype=torch.bfloat16)
        abl_tbl = ablate_all[l_idx].to(device="cuda", dtype=torch.bfloat16) if ablate_all is not None and ablate_beta > 0 else None

        def make_hook(a_tbl, u_tbl, beta, split_res):
            def fwd(self, positions, hidden_states, residual):
                out_h, out_r = self._orig_forward(positions, hidden_states, residual)
                p_ids = state["tok_pair_ids"]
                sm = state["tok_steer_mask"]
                delta = a_tbl[p_ids].to(out_h.dtype)
                if u_tbl is not None:
                    u = u_tbl[p_ids].to(out_h.dtype)
                    res_stream = (out_h + out_r) if (split_res and out_r is not None) else out_h
                    proj = (res_stream * u).sum(dim=-1, keepdim=True).clamp(min=0)
                    delta = delta - beta * proj * u
                if sm is not None:
                    delta = delta * sm.to(out_h.dtype)
                out_h = out_h + delta
                return out_h, out_r
            return fwd

        layer.forward = MethodType(make_hook(add_tbl, abl_tbl, ablate_beta, is_split_residual), layer)

    try:
        outputs = llm.chat(msgs, sampling_params=params)
    finally:
        runner.execute_model = orig_execute
        for l_idx, orig in originals:
            layers[l_idx].forward = orig
            if hasattr(layers[l_idx], "_orig_forward"):
                delattr(layers[l_idx], "_orig_forward")

    grouped = {}
    for (src, tgt, j, q), o in zip(meta, outputs):
        grouped.setdefault((src, tgt), []).append({
            "question_idx": j,
            "input": q,
            "output": o.outputs[0].text.strip(),
            "original_prompt": q,
        })
    return grouped


def run_lape_steering(
    llm,
    pairs: list,
    questions: dict,
    lang_to_idx: dict,
    lape_masks,
    lape_boosts,
    alpha: float,
    layer_range,
    suppress_src: bool,
    params,
):
    """Run LAPE MLP neuron steering grouped by target language (or pair if suppress_src)."""
    layers = get_layers(llm)
    grouped = {}

    if not suppress_src:
        targets = sorted({t for _, t in pairs})
        for ti, tgt in enumerate(targets, 1):
            t_idx = lang_to_idx[tgt]
            t_pairs = [(s, t) for s, t in pairs if t == tgt]
            originals = []
            for l_idx in layer_range:
                act_idx = lape_masks[t_idx][l_idx]
                if act_idx.numel() == 0:
                    continue
                mlp = layers[l_idx].mlp
                originals.append((l_idx, mlp.forward))
                mlp._orig_forward = mlp.forward
                a_gpu = act_idx.cuda()
                b_gpu = lape_boosts[t_idx][l_idx].cuda()

                def make_mlp_hook(a_i, b_v):
                    def fwd(self, x):
                        gate_up, _ = self.gate_up_proj(x)
                        half = gate_up.size(-1) // 2
                        activated = F.silu(gate_up[..., :half]).clone()
                        activated[..., a_i] = activated[..., a_i] + alpha * b_v.to(activated.dtype)
                        out, _ = self.down_proj(activated * gate_up[..., half:])
                        return out
                    return fwd

                mlp.forward = MethodType(make_mlp_hook(a_gpu, b_gpu), mlp)

            try:
                msgs, meta = [], []
                for src, _ in t_pairs:
                    for j, q in enumerate(questions[src]):
                        msgs.append([{"role": "user", "content": q}])
                        meta.append((src, j, q))
                outputs = llm.chat(msgs, sampling_params=params)
            finally:
                for l_idx, orig in originals:
                    layers[l_idx].mlp.forward = orig
                    delattr(layers[l_idx].mlp, "_orig_forward")

            for (src, j, q), o in zip(meta, outputs):
                grouped.setdefault((src, tgt), []).append({
                    "question_idx": j,
                    "input": q,
                    "output": o.outputs[0].text.strip(),
                    "original_prompt": q,
                })
            print(f"  LAPE [{ti}/{len(targets)}] tgt={tgt} done", flush=True)
    else:
        for i, (src, tgt) in enumerate(pairs, 1):
            s_idx, t_idx = lang_to_idx[src], lang_to_idx[tgt]
            originals = []
            for l_idx in layer_range:
                act_idx = lape_masks[t_idx][l_idx]
                deact_idx = lape_masks[s_idx][l_idx]
                if act_idx.numel() == 0 and deact_idx.numel() == 0:
                    continue
                mlp = layers[l_idx].mlp
                originals.append((l_idx, mlp.forward))
                mlp._orig_forward = mlp.forward
                a_gpu = act_idx.cuda() if act_idx.numel() > 0 else None
                b_gpu = lape_boosts[t_idx][l_idx].cuda() if act_idx.numel() > 0 else None
                d_gpu = deact_idx.cuda() if deact_idx.numel() > 0 else None

                def make_mlp_hook(a_i, b_v, d_i):
                    def fwd(self, x):
                        gate_up, _ = self.gate_up_proj(x)
                        half = gate_up.size(-1) // 2
                        activated = F.silu(gate_up[..., :half]).clone()
                        if d_i is not None:
                            activated.index_fill_(-1, d_i, 0.0)
                        if a_i is not None:
                            activated[..., a_i] = activated[..., a_i] + alpha * b_v.to(activated.dtype)
                        out, _ = self.down_proj(activated * gate_up[..., half:])
                        return out
                    return fwd

                mlp.forward = MethodType(make_mlp_hook(a_gpu, b_gpu, d_gpu), mlp)

            try:
                qs = questions[src]
                outputs = llm.chat([[{"role": "user", "content": q}] for q in qs], sampling_params=params)
            finally:
                for l_idx, orig in originals:
                    layers[l_idx].mlp.forward = orig
                    delattr(layers[l_idx].mlp, "_orig_forward")

            grouped[(src, tgt)] = [
                {"question_idx": j, "input": q, "output": o.outputs[0].text.strip(), "original_prompt": q}
                for j, (q, o) in enumerate(zip(qs, outputs))
            ]
    return grouped


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--components", type=Path, required=True)
    p.add_argument("--method", required=True,
                   choices=["diffmean", "diffmean_ovr", "lda_pair", "lda_ovr",
                            "probe", "probe_ovr", "hybrid_probe_dm", "norm_steer", "pca_subspace", "lape"])
    p.add_argument("--space", default="raw", choices=["raw", "chat"])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--ablate-beta", type=float, default=0.0)
    p.add_argument("--layer-start", type=int, default=0)
    p.add_argument("--layer-end", type=int, default=None)
    p.add_argument("--schedule", default="flat", choices=["flat", "bell", "ramp", "late_bell"])
    p.add_argument("--phase", default="all", choices=["all", "decode_last"])
    p.add_argument("--lape-top-rate", type=float, default=0.02)
    p.add_argument("--lape-suppress-src", action="store_true")
    p.add_argument("--tag", default=None)
    p.add_argument("--questions-dir", type=Path, default=Path("data/validation"))
    p.add_argument("--out", type=Path, default=Path("generations"))
    p.add_argument("-k", "--num-questions", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    comp = torch.load(args.components, map_location="cpu", weights_only=False)
    langs = comp["langs"]
    lang_to_idx = {c: i for i, c in enumerate(langs)}
    num_layers = comp["num_layers"]
    layer_end = args.layer_end if args.layer_end is not None else num_layers
    layer_range = range(args.layer_start, min(layer_end, num_layers))

    pairs = L.pairs("t1")
    sources = sorted({s for s, _ in pairs})
    questions = load_questions(args.questions_dir, sources, args.num_questions)

    model_short = args.model.split("/")[-1]
    tag = args.tag or f"{args.method}_{args.space}_a{args.alpha}_l{args.layer_start}-{layer_end}_{args.schedule}"
    out_dir = args.out / model_short / "t1" / tag

    if all((out_dir / f"{s}_to_{t}.json").exists() for s, t in pairs):
        print(f"All 90 pairs already exist in {out_dir}, skipping.")
        return 0

    print(f"Loading {args.model} (vLLM V0, single-batch) for {tag}...", flush=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=max(1, torch.cuda.device_count()),
        max_model_len=args.max_model_len,
        max_num_seqs=48,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    is_split_residual = "llama" in args.model.lower()
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=0)

    if args.method == "lape":
        lape_masks, lape_boosts = compute_lape_masks(comp["raw"], top_rate=args.lape_top_rate)
        grouped = run_lape_steering(
            llm, pairs, questions, lang_to_idx, lape_masks, lape_boosts,
            args.alpha, layer_range, args.lape_suppress_src, params,
        )
    else:
        add_all, ablate_all = compute_pair_tensors(
            args.method, args.space, comp, pairs, lang_to_idx,
            args.alpha, args.layer_start, layer_end, args.schedule, args.ablate_beta,
        )
        grouped = run_batched_vector_steering(
            llm, pairs, questions, add_all, ablate_all, args.ablate_beta,
            layer_range, is_split_residual, params, phase=args.phase,
        )

    for (src, tgt), results in grouped.items():
        write_json(out_dir / f"{src}_to_{tgt}.json", {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": tag,
            "track": "t1",
            "results": results,
        })

    print(f"Done {tag} ({len(grouped)} pairs) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
