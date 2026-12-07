"""Residual-stream steering and capture hooks for vLLM 0.10.1 (V0 engine).

Requires VLLM_USE_V1=0 and LLM(enforce_eager=True, enable_prefix_caching=False).

Residual stream at the output of decoder layer l:
  llama   : hidden_states + residual  (the next layer's fused add-norm sums them)
  cohere2 : hidden_states             (parallel block returns residual + attn + mlp;
                                       the next layer ignores the residual it is passed)
Adding a vector to `hidden_states` therefore shifts the residual stream for both.

Every control call goes through LLM.apply_model, so it also works when vLLM runs
workers in other processes (tensor parallel on the organizers' GPUs).
"""

from dataclasses import dataclass
from functools import partial

import torch

CAPTURE = {"llama": "sum", "cohere2": "hidden", "cohere": "hidden"}
SCOPES = ("all", "prefill")


@dataclass
class Edit:
    """Add `vec` to the residual stream after decoder layer `layer`.

    scope="all": every token. scope="prefill": only tokens processed in a prefill
    step (the prompt, or prompt + already-generated tokens re-fed as a prompt).
    """
    layer: int
    vec: torch.Tensor
    scope: str = "all"

    def __post_init__(self):
        if self.scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}, got {self.scope!r}")


def vllm_attn_metadata():
    """V0 attention metadata of the current step (prefill tokens come first); None outside a step."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if isinstance(md, dict):
        raise RuntimeError("V1 attention metadata found: export VLLM_USE_V1=0")
    return md


def _num_prefill(md):
    return 0 if md is None else md.num_prefill_tokens


def _prefill_last_indices(md):
    """Flat index of the last token of every prefill sequence in this step."""
    qsl = md.query_start_loc[:md.num_prefills + 1]
    return qsl[1:].long() - 1


def decoder_layers(model):
    return model.model.layers


class Steerer:
    """Owns the forward hooks on one model instance (lives inside the vLLM worker)."""

    def __init__(self, model, arch: str, meta_fn=vllm_attn_metadata):
        if arch not in CAPTURE:
            raise ValueError(f"unsupported arch {arch!r}; known: {sorted(CAPTURE)}")
        self.arch = arch
        self.layers = decoder_layers(model)
        self.meta_fn = meta_fn
        self.edits = {}
        self.capture = None
        self.handles = [layer.register_forward_hook(partial(self._hook, i))
                        for i, layer in enumerate(self.layers)]
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype

    # -- steering ---------------------------------------------------------- #
    def set_edits(self, edits: list):
        by_layer = {}
        for layer, vec, scope in edits:
            if not 0 <= layer < len(self.layers):
                raise ValueError(f"layer {layer} out of range 0..{len(self.layers) - 1}")
            by_layer.setdefault(layer, []).append(
                (vec.to(self.device, self.dtype), scope))
        self.edits = by_layer

    # -- capture (mean vectors) -------------------------------------------- #
    def start_capture(self, where: str = "positions", min_position: int = 1):
        """where="positions": every prefill token at position >= min_position.
        where="last": only the last token of each prefill sequence."""
        if where not in ("positions", "last"):
            raise ValueError(where)
        self.capture = {"where": where, "min_position": min_position,
                        "sum": [None] * len(self.layers), "count": 0}

    def stop_capture(self):
        cap, self.capture = self.capture, None
        sums = torch.stack([s.cpu() for s in cap["sum"]]) if cap["sum"][0] is not None else None
        return {"sum": sums, "count": cap["count"]}

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles, self.edits, self.capture = [], {}, None

    # ---------------------------------------------------------------------- #
    def _hook(self, idx, module, args, output):
        if self.capture is not None:
            self._capture(idx, args, output)
        edits = self.edits.get(idx)
        if not edits:
            return None
        hidden, residual = output
        n_pre = None
        hidden = hidden.clone()
        for vec, scope in edits:
            if scope == "all":
                hidden += vec
            else:
                if n_pre is None:
                    n_pre = _num_prefill(self.meta_fn())
                if n_pre:
                    hidden[:n_pre] += vec
        return hidden, residual

    def _capture(self, idx, args, output):
        md = self.meta_fn()
        n_pre = _num_prefill(md)
        if not n_pre:
            return
        cap = self.capture
        hidden, residual = output
        stream = hidden[:n_pre] if CAPTURE[self.arch] == "hidden" else (hidden[:n_pre] + residual[:n_pre])
        if cap["where"] == "last":
            mask = torch.zeros(n_pre, dtype=torch.bool, device=stream.device)
            mask[_prefill_last_indices(md)] = True
        else:
            mask = args[0][:n_pre] >= cap["min_position"]
        s = stream[mask].float().sum(0)
        cap["sum"][idx] = s if cap["sum"][idx] is None else cap["sum"][idx] + s
        if idx == 0:
            cap["count"] += int(mask.sum())


# --------------------------------------------------------------------------- #
# Worker-side functions (picklable; run via LLM.apply_model)
# --------------------------------------------------------------------------- #
def _install(model, arch):
    if getattr(model, "_clas_steerer", None) is None:
        model._clas_steerer = Steerer(model, arch)
    return len(model._clas_steerer.layers)


def _set(model, edits):
    model._clas_steerer.set_edits(edits)


def _start_capture(model, where, min_position):
    model._clas_steerer.start_capture(where, min_position)


def _stop_capture(model):
    return model._clas_steerer.stop_capture()


def _remove(model):
    st = getattr(model, "_clas_steerer", None)
    if st is not None:
        st.remove()
        model._clas_steerer = None


def model_arch(llm) -> str:
    return llm.llm_engine.model_config.hf_config.model_type


class VLLMSteering:
    """Driver-side handle: install once, then set edits per language pair."""

    def __init__(self, llm, arch: str = None):
        self.llm = llm
        self.arch = arch or model_arch(llm)
        self.num_layers = llm.apply_model(partial(_install, arch=self.arch))[0]

    def set(self, edits: list):
        payload = [(e.layer, e.vec.detach().float().cpu(), e.scope) for e in edits]
        self.llm.apply_model(partial(_set, edits=payload))

    def clear(self):
        self.llm.apply_model(partial(_set, edits=[]))

    def start_capture(self, where: str = "positions", min_position: int = 1):
        self.llm.apply_model(partial(_start_capture, where=where, min_position=min_position))

    def stop_capture(self) -> dict:
        return self.llm.apply_model(_stop_capture)[0]

    def remove(self):
        self.llm.apply_model(_remove)
