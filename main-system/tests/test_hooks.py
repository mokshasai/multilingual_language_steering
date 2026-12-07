"""Hook math on mock layers that copy vLLM 0.10.1's Llama and Cohere decoder-layer contracts."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from clas_steer.steer.hooks import Steerer

H = 8


class LlamaLayer(nn.Module):
    """vLLM LlamaDecoderLayer contract: returns (mlp_out, residual); stream = sum."""

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(H, H)

    def forward(self, positions, hidden, residual):
        residual = hidden if residual is None else hidden + residual
        return self.f(torch.tanh(residual)), residual


class CohereLayer(nn.Module):
    """vLLM CohereDecoderLayer contract: ignores incoming residual, returns (stream, input)."""

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(H, H)

    def forward(self, positions, hidden, residual):
        residual = hidden
        return residual + self.f(torch.tanh(hidden)), residual


class Model(nn.Module):
    def __init__(self, layer_cls, n=3):
        super().__init__()
        torch.manual_seed(0)
        self.model = SimpleNamespace(layers=nn.ModuleList([layer_cls() for _ in range(n)]))
        self._mods = self.model.layers
        self.arch = "llama" if layer_cls is LlamaLayer else "cohere2"

    def forward(self, positions, x):
        h, r = x, None
        for layer in self.model.layers:
            h, r = layer(positions, h, r)
        return h + r if self.arch == "llama" else h


def md(n_prefill, qsl=None, n_seqs=None):
    return SimpleNamespace(num_prefill_tokens=n_prefill, num_prefills=n_seqs,
                           query_start_loc=None if qsl is None else torch.tensor(qsl))


@pytest.fixture(params=[LlamaLayer, CohereLayer])
def setup(request):
    m = Model(request.param)
    state = {"md": md(5)}
    st = Steerer(m, m.arch, meta_fn=lambda: state["md"])
    x = torch.randn(5, H)
    pos = torch.tensor([0, 1, 2, 0, 1])
    return m, st, state, x, pos


@torch.no_grad()
def test_last_layer_vec_shifts_final_stream_exactly(setup):
    m, st, _, x, pos = setup
    base = m(pos, x)
    v = torch.randn(H)
    st.set_edits([(2, v, "all")])
    assert torch.allclose(m(pos, x), base + v, atol=1e-5)


@torch.no_grad()
def test_zero_vector_identical_and_remove_restores(setup):
    m, st, _, x, pos = setup
    base = m(pos, x)
    st.set_edits([(1, torch.zeros(H), "all")])
    assert torch.equal(m(pos, x), base)
    st.set_edits([(1, torch.randn(H), "all")])
    assert not torch.allclose(m(pos, x), base)
    st.remove()
    assert torch.equal(m(pos, x), base)


@torch.no_grad()
def test_mid_layer_edit_propagates(setup):
    m, st, _, x, pos = setup
    base = m(pos, x)
    st.set_edits([(0, torch.randn(H), "all")])
    assert not torch.allclose(m(pos, x), base)


@torch.no_grad()
def test_prefill_scope_only_touches_prefill_tokens(setup):
    m, st, state, x, pos = setup
    base = m(pos, x)
    v = torch.randn(H)
    state["md"] = md(3)
    st.set_edits([(2, v, "prefill")])
    out = m(pos, x)
    assert torch.allclose(out[:3], base[:3] + v, atol=1e-5)
    assert torch.allclose(out[3:], base[3:], atol=1e-6)


@torch.no_grad()
def test_prefill_scope_inactive_in_decode_and_outside_steps(setup):
    m, st, state, x, pos = setup
    base = m(pos, x)
    st.set_edits([(2, torch.randn(H), "prefill")])
    for meta in (md(0), None):
        state["md"] = meta
        assert torch.allclose(m(pos, x), base, atol=1e-6)


@torch.no_grad()
def test_mixed_scopes_add(setup):
    m, st, state, x, pos = setup
    base = m(pos, x)
    a, b = torch.randn(H), torch.randn(H)
    state["md"] = md(2)
    st.set_edits([(2, a, "prefill"), (2, b, "all")])
    out = m(pos, x)
    assert torch.allclose(out[:2], base[:2] + a + b, atol=1e-5)
    assert torch.allclose(out[2:], base[2:] + b, atol=1e-5)


def stream_at_layer(m, pos, x, idx):
    h, r = x, None
    for i, layer in enumerate(m.model.layers):
        h, r = layer(pos, h, r)
        if i == idx:
            return h + r if m.arch == "llama" else h


@torch.no_grad()
def test_capture_positions_mean(setup):
    m, st, state, x, pos = setup
    st.start_capture("positions", min_position=1)
    m(pos, x)
    cap = st.stop_capture()
    keep = pos >= 1
    assert cap["count"] == int(keep.sum())
    for idx in range(3):
        expect = stream_at_layer(m, pos, x, idx)[keep].sum(0)
        assert torch.allclose(cap["sum"][idx], expect, atol=1e-5)


@torch.no_grad()
def test_capture_last_token_per_sequence(setup):
    m, st, state, x, pos = setup
    state["md"] = md(5, qsl=[0, 3, 5], n_seqs=2)
    st.start_capture("last")
    m(pos, x)
    cap = st.stop_capture()
    assert cap["count"] == 2
    expect = stream_at_layer(m, pos, x, 1)[[2, 4]].sum(0)
    assert torch.allclose(cap["sum"][1], expect, atol=1e-5)


@torch.no_grad()
def test_capture_ignores_decode_tokens(setup):
    m, st, state, x, pos = setup
    state["md"] = md(3)
    st.start_capture("positions", min_position=0)
    m(pos, x)
    assert st.stop_capture()["count"] == 3


def test_bad_layer_and_arch():
    m = Model(LlamaLayer)
    with pytest.raises(ValueError):
        Steerer(m, "gpt2", meta_fn=lambda: None)
    st = Steerer(m, "llama", meta_fn=lambda: None)
    with pytest.raises(ValueError):
        st.set_edits([(3, torch.zeros(H), "all")])
