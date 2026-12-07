"""Per-pair steering plans.

Strength is k * (mu_tgt - mu_src) (k = 1 is exact mean matching). Alpha appears only
in `alpha_delta`, used solely for the B2 reproduction of CLaS-Bench DiffMean.

A steering config is a JSON dict; per-target overrides replace global keys:
{
  "kind": "raw",              # vectors/<model>/<kind>/<lang>.pt
  "layer": 16, "k": 1.0,
  "window": null,             # int N: steer prompt + first N generated tokens, then stop
  "beta": 0.0, "neighbours": {"ru": "bul_Cyrl"},   # look-alike push per target
  "alpha": null,              # B2 only: alpha * unit(mu_t - mu_s), replaces k
  "refusal": null,            # {"path": ".../refusal.pt", "layer": 10, "k": 1.0}, always on
  "overrides": {"mt": {"k": 0.75}}
}
"""

from pathlib import Path

import torch

from .hooks import Edit

DEFAULTS = {"kind": "raw", "layer": 16, "k": 1.0, "window": None, "beta": 0.0,
            "neighbours": {}, "alpha": None, "refusal": None}


def save_vectors(path: Path, vectors: torch.Tensor, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vectors": vectors.float().cpu(), "meta": meta}, path)


def load_vectors(path: Path) -> torch.Tensor:
    return torch.load(path, map_location="cpu")["vectors"].float()


class MeanStore:
    """Lazy loader for vectors/<model>/<kind>/<lang>.pt, shape [num_layers, hidden]."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.cache = {}

    def __call__(self, kind: str, lang: str) -> torch.Tensor:
        key = (kind, lang)
        if key not in self.cache:
            path = self.root / kind / f"{lang}.pt"
            if not path.exists():
                raise FileNotFoundError(f"missing mean vector {path}")
            self.cache[key] = load_vectors(path)
        return self.cache[key]


def resolve(config: dict, tgt: str) -> dict:
    cfg = {**DEFAULTS, **{k: v for k, v in config.items() if k != "overrides"}}
    cfg.update(config.get("overrides", {}).get(tgt, {}))
    return cfg


def language_delta(mu_s, mu_t, layer, k, mu_n=None, beta=0.0):
    d = mu_t[layer] - mu_s[layer]
    if mu_n is not None and beta:
        d = d + beta * (mu_t[layer] - mu_n[layer])
    return k * d


def alpha_delta(mu_s, mu_t, layer, alpha):
    d = mu_t[layer] - mu_s[layer]
    return alpha * d / d.norm()


def build_edits(cfg: dict, means: MeanStore, src: str, tgt: str, language_scope: str = "all") -> list:
    """Edits for one pair. language_scope="prefill" is window stage 2."""
    edits = []
    if src != tgt:
        mu_s, mu_t = means(cfg["kind"], src), means(cfg["kind"], tgt)
        if cfg["alpha"] is not None:
            vec = alpha_delta(mu_s, mu_t, cfg["layer"], cfg["alpha"])
        else:
            nb = cfg["neighbours"].get(tgt)
            mu_n = means(cfg["kind"], nb) if nb and cfg["beta"] else None
            vec = language_delta(mu_s, mu_t, cfg["layer"], cfg["k"], mu_n, cfg["beta"])
        edits.append(Edit(cfg["layer"], vec, language_scope))
    ref = cfg["refusal"]
    if ref:
        r = load_vectors(Path(ref["path"]))
        edits.append(Edit(ref["layer"], ref.get("k", 1.0) * r[ref["layer"]], "all"))
    return edits


def describe(cfg: dict, src: str, tgt: str) -> str:
    if src == tgt and not cfg["refusal"]:
        return "none"
    parts = [f"{cfg['kind']}_L{cfg['layer']}",
             f"a{cfg['alpha']}" if cfg["alpha"] is not None else f"k{cfg['k']}"]
    nb = cfg["neighbours"].get(tgt)
    if nb and cfg["beta"]:
        parts.append(f"nb{nb}_b{cfg['beta']}")
    if cfg["window"] is not None:
        parts.append(f"win{cfg['window']}")
    if cfg["refusal"]:
        name = Path(cfg["refusal"]["path"]).stem
        ref = "ref" if name == "refusal" else f"ref-{name.removeprefix('refusal_')}"
        parts.append(f"{ref}_L{cfg['refusal']['layer']}_k{cfg['refusal'].get('k', 1.0)}")
    return "+".join(parts)
