"""Phase 7 — server-side helpers for voice-originated queries.

DataPilot's server NEVER receives audio. Speech recognition happens in the user's browser; only the
confirmed *text* of a question reaches POST /api/query, and it is passed unchanged to the existing
Phase 6 engine (modules/nl_query.py). This module only validates and annotates that text.
"""
from __future__ import annotations

import re
from typing import Optional

MAX_QUERY_CHARS = 500
_LANG_RE = re.compile(r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8}){0,2}$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

ENGLISH_ONLY_NOTE = (
    "Voice input was recognised in a non-English language, but DataPilot's query engine understands English "
    "questions only. Re-ask in English, or use English column names in your question."
)


def clean_query_text(raw: Optional[str]) -> str:
    """Strip control characters, collapse whitespace, enforce non-empty and length limits."""
    text = _CONTROL.sub("", raw or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        raise ValueError("Type or say a question first.")
    if len(text) > MAX_QUERY_CHARS:
        raise ValueError(f"Question is too long ({len(text)} characters). Please keep it under {MAX_QUERY_CHARS}.")
    return text


def clean_lang(lang: Optional[str]) -> Optional[str]:
    """Validate a BCP-47-style tag such as 'en-US' or 'ta-IN'. None / '' -> None."""
    if lang is None or lang == "":
        return None
    if not _LANG_RE.match(lang):
        raise ValueError("Invalid language tag.")
    return lang


def is_english(lang: Optional[str]) -> bool:
    return bool(lang) and re.match(r"^en(-|$)", lang, re.I) is not None


def advisory(input_mode: str, lang: Optional[str], status: str) -> Optional[str]:
    """Extra hint when a non-English voice question could not be answered."""
    if input_mode == "voice" and lang and not is_english(lang) and status != "SUCCESS":
        return ENGLISH_ONLY_NOTE
    return None
