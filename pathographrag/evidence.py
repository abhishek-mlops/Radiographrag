"""Source-quote checks and stable caption identifiers used by the radiology pipeline."""
from __future__ import annotations

import hashlib
import re

_CHAR_MAP = str.maketrans({
    "\u2212": "-", "\u2013": "-", "\u2014": "-", "\u2010": "-", "\u2011": "-",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\uff0b": "+", "\u00d7": "x",
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u00b5": "u",
    "\u03bc": "u", "\u03b1": "alpha", "\u03b2": "beta", "\u03ba": "kappa",
    "\u03bb": "lambda",
})


def _prep(text: str) -> str:
    text = str(text or "").translate(_CHAR_MAP).lower()
    return re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", "", text)


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9+\-%/]", "", _prep(text))


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _prep(text))


def quote_match(quote: str, text: str) -> str:
    """Return exact, approximate, or none according to normalized source-text matching."""
    parts = [part for part in re.split(r"\.{3,}|\u2026|\[\.\.\.\]", str(quote or "")) if _compact(part)]
    if len(parts) > 1:
        levels = [quote_match(part, text) for part in parts]
        return "none" if "none" in levels else "approximate" if "approximate" in levels else "exact"
    normalized_quote = _compact(quote)
    if not normalized_quote:
        return "none"
    if normalized_quote in _compact(text):
        return "exact"
    quote_tokens = _tokens(quote)
    text_tokens = set(_tokens(text))
    if quote_tokens and sum(token in text_tokens for token in quote_tokens) / len(quote_tokens) >= 0.8:
        return "approximate"
    return "none"


def caption_key(caption: str) -> str:
    return hashlib.sha1(str(caption).encode("utf-8")).hexdigest()[:16]
