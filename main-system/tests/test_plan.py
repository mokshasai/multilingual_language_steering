import pytest
import torch

from clas_steer.steer.plan import (MeanStore, alpha_delta, build_edits, describe, language_delta,
                                   resolve, save_vectors)

NL, H = 4, 6


@pytest.fixture
def store(tmp_path):
    torch.manual_seed(0)
    mus = {lang: torch.randn(NL, H) for lang in ["en", "de", "ru", "bul_Cyrl"]}
    for lang, v in mus.items():
        save_vectors(tmp_path / "raw" / f"{lang}.pt", v, {"lang": lang})
    save_vectors(tmp_path / "refusal.pt", torch.randn(NL, H), {"kind": "refusal"})
    return MeanStore(tmp_path), mus, tmp_path


def test_k_units(store):
    _, mus, _ = store
    d = language_delta(mus["en"], mus["de"], 2, 1.25)
    assert torch.allclose(d, 1.25 * (mus["de"][2] - mus["en"][2]))


def test_neighbour_push(store):
    _, mus, _ = store
    d = language_delta(mus["en"], mus["ru"], 1, 1.0, mus["bul_Cyrl"], 0.5)
    expect = (mus["ru"][1] - mus["en"][1]) + 0.5 * (mus["ru"][1] - mus["bul_Cyrl"][1])
    assert torch.allclose(d, expect)


def test_alpha_is_unit_scaled(store):
    _, mus, _ = store
    assert torch.isclose(alpha_delta(mus["en"], mus["de"], 0, 5.0).norm(), torch.tensor(5.0))


def test_resolve_overrides():
    cfg = resolve({"layer": 16, "k": 1.0, "overrides": {"mt": {"k": 0.75}}}, "mt")
    assert cfg["k"] == 0.75 and cfg["layer"] == 16 and cfg["window"] is None
    assert resolve({"k": 1.0, "overrides": {"mt": {"k": 0.75}}}, "sw")["k"] == 1.0


def test_build_edits(store):
    means, mus, root = store
    cfg = resolve({"layer": 2, "k": 1.0, "beta": 0.5, "neighbours": {"ru": "bul_Cyrl"}}, "ru")
    (e,) = build_edits(cfg, means, "en", "ru")
    assert e.layer == 2 and e.scope == "all"
    assert torch.allclose(e.vec, language_delta(mus["en"], mus["ru"], 2, 1.0, mus["bul_Cyrl"], 0.5))
    (e2,) = build_edits(cfg, means, "en", "ru", language_scope="prefill")
    assert e2.scope == "prefill"


def test_same_language_and_refusal(store):
    means, _, root = store
    cfg = resolve({"layer": 2, "refusal": {"path": str(root / "refusal.pt"), "layer": 1, "k": 2.0}}, "en")
    edits = build_edits(cfg, means, "en", "en", language_scope="prefill")
    assert len(edits) == 1 and edits[0].layer == 1 and edits[0].scope == "all"
    edits = build_edits(cfg, means, "de", "en", language_scope="prefill")
    assert [e.scope for e in edits] == ["prefill", "all"]


def test_describe():
    cfg = resolve({"layer": 16, "k": 1.0, "window": 16}, "de")
    assert describe(cfg, "en", "de") == "raw_L16+k1.0+win16"
    assert describe(resolve({}, "en"), "en", "en") == "none"


def test_missing_vector(store):
    means, _, _ = store
    with pytest.raises(FileNotFoundError):
        means("raw", "xx")
