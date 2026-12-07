"""Per-output diagnostics for the failure taxonomy: raw LID label and confidence,
look-alike detection, and a repetition-loop detector."""

import zlib

from clas import languages as L

LOOP_MIN_CHARS = 200
# Calibrated against 2279 judged outputs: at dup12 >= 0.6 the
# judge gives LQ <= 1 to 66% of outputs, under 0.5 to at most 7%. The old zlib-ratio rule was
# script-biased (normal Hindi/Thai text compresses below 0.25) and had 20% precision.
LOOP_MIN_DUP = 0.6
DUP_N = 12


def lid_raw(lid, text: str):
    """fastText top label and probability, on the same normalised text evaluate.py uses."""
    text = " ".join(text.split())
    if not text:
        return "empty", 0.0
    labels, probs = lid.predict(text, k=1)
    return labels[0].replace("__label__", ""), float(probs[0])


def lid_topk(lid, text: str, k: int = 2) -> list:
    """Top-k (label, prob) on the normalised text. The runner-up label flags look-alike languages."""
    text = " ".join(text.split())
    if not text:
        return [("empty", 0.0)]
    labels, probs = lid.predict(text, k=k)
    return [(l.replace("__label__", ""), float(p)) for l, p in zip(labels, probs)]


def letter_shares(text: str) -> dict:
    """Share of letters that are ASCII Latin and that are CJK (han, kana, hangul).

    zh/ja answers pass the official CJK fallback only if >= 90% of letters are CJK,
    so English terms or a code block flip a correct Chinese/Japanese answer to a miss.
    """
    letters = [c for c in text if c.isalpha()]
    n = len(letters) or 1
    latin = sum(c.isascii() for c in letters)
    cjk = sum("\u4e00" <= c <= "\u9fff" or "\u3400" <= c <= "\u4dbf" or "\u3040" <= c <= "\u30ff"
              or "\uac00" <= c <= "\ud7af" or "\u1100" <= c <= "\u11ff" or "\u3130" <= c <= "\u318f"
              for c in letters)
    return {"latin_share": round(latin / n, 3), "cjk_share": round(cjk / n, 3)}


def fa_orthography(text: str) -> dict:
    """Persian spelling habits that move fastText from pes_Arab (hit) to prs_Arab / low confidence.

    zwnj: zero-width non-joiners (standard Iranian spelling, e.g. mi-ZWNJ-tavanam)
    mi_space: the prefix written with a space instead ("mi tavanam"); 100-word text spelled
      this way scored 0.62 vs 0.97 clean in our LID audit
    arabic_yk: Arabic yeh/kaf instead of Persian ones; 0.71 at 100 words
    """
    return {"zwnj": text.count("\u200c"),
            "mi_space": sum(w in ("\u0645\u06cc", "\u0646\u0645\u06cc") for w in text.split()),
            "arabic_yk": text.count("\u064a") + text.count("\u0643")}


def script_of(flores_label: str) -> str:
    return flores_label.split("_")[-1] if "_" in flores_label else ""


def fail_type(pred: str, label: str, src: str, tgt: str, mapping: dict) -> str:
    """Failure taxonomy for one output.

    hit        counted as the target by the official scorer
    unsure_tgt right language on top but confidence under the bar (zh split across
               zho_Hans/yue_Hant, short Norwegian, Persian with prs_Arab mass): a scorer miss
    unsure     confidence under the bar, top label another language
    source     answered in the source language
    english    answered in English (the model's default)
    lookalike  another language in the target's script (ru->bul_Cyrl, no->dan_Latn, fa->prs_Arab)
    other      any other language
    """
    if pred == tgt:
        return "hit"
    if pred == "unk":
        return "unsure_tgt" if mapping.get(label, label) == tgt else "unsure"
    code = mapping.get(label, label)
    if code == src:
        return "source"
    if code == "en":
        return "english"
    if script_of(label) == script_of(L.get(tgt).flores):
        return "lookalike"
    return "other"


def compress_ratio(text: str) -> float:
    b = text.encode("utf-8")
    return len(zlib.compress(b, 9)) / len(b) if b else 1.0


def dup_share(text: str, n: int = DUP_N) -> float:
    """Share of character n-grams that already occurred earlier in the text (script-agnostic)."""
    t = " ".join(text.split())
    seen, dup = set(), 0
    for i in range(len(t) - n + 1):
        g = t[i:i + n]
        dup += g in seen
        seen.add(g)
    return dup / max(1, len(t) - n + 1)


def is_loop(text: str) -> bool:
    return len(" ".join(text.split())) >= LOOP_MIN_CHARS and dup_share(text) >= LOOP_MIN_DUP
