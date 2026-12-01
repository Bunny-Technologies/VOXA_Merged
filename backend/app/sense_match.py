"""Deterministic sense matching for campaign-local intents."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Mapping, Sequence, Set


_STOPWORDS = {
    "a", "an", "and", "are", "can", "could", "do", "does", "for", "i",
    "in", "is", "it", "me", "my", "of", "on", "please", "tell", "the",
    "this", "to", "what", "which", "would", "you", "your",
    "hai", "hain", "ka", "ke", "ki", "ko", "kya", "mera", "meri",
    "mujhe", "please", "batao", "bataye", "batana",
    "क्या", "का", "के", "की", "को", "है", "हैं", "मुझे", "बताइए",
}

_NUKTA_EQUIVALENTS = str.maketrans(
    {
        "क़": "क",
        "ख़": "ख",
        "ग़": "ग",
        "ज़": "ज",
        "ड़": "ड",
        "ढ़": "ढ",
        "फ़": "फ",
        "य़": "य",
    }
)


def fold_text(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or "").lower())
    text = text.translate(_NUKTA_EQUIVALENTS).replace("\u093c", "")
    return re.sub(r"\s+", " ", text).strip()


def sense_tokens(value: Any) -> Set[str]:
    return {
        token
        for token in re.findall(
            r"[a-z0-9]+|[\u0900-\u097f]+",
            fold_text(value),
        )
        if token not in _STOPWORDS and len(token) > 1
    }


def _phrase_score(query: Set[str], phrase: Set[str]) -> Dict[str, float]:
    if not query or not phrase:
        return {"score": 0.0, "matched_tokens": 0}
    overlap = len(query & phrase)
    if not overlap:
        return {"score": 0.0, "matched_tokens": 0}
    score = (2.0 * overlap) / (len(query) + len(phrase))
    return {"score": score, "matched_tokens": overlap}


def rank_intents(
    text: str,
    local_intents: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    query = sense_tokens(text)
    ranked: List[Dict[str, Any]] = []
    for raw_name, raw_item in local_intents.items():
        if not isinstance(raw_item, Mapping):
            continue
        best_score = 0.0
        best_overlap = 0
        best_phrase = ""
        phrases: Sequence[Any] = (
            raw_item.get("phrases")
            or raw_item.get("keywords")
            or raw_item.get("examples")
            or []
        )
        for raw_phrase in phrases:
            result = _phrase_score(query, sense_tokens(raw_phrase))
            if (
                result["score"] > best_score
                or (
                    result["score"] == best_score
                    and result["matched_tokens"] > best_overlap
                )
            ):
                best_score = result["score"]
                best_overlap = int(result["matched_tokens"])
                best_phrase = str(raw_phrase)
        if best_score <= 0:
            continue
        try:
            priority = int(raw_item.get("priority", 70) or 70)
        except (TypeError, ValueError):
            priority = 70
        ranked.append(
            {
                "intent": str(raw_name),
                "score": round(best_score, 4),
                "matched_tokens": best_overlap,
                "matched_phrase": best_phrase,
                "priority": priority,
            }
        )
    return sorted(
        ranked,
        key=lambda item: (
            item["score"],
            item["matched_tokens"],
            item["priority"],
        ),
        reverse=True,
    )


def sense_match(
    text: str,
    local_intents: Mapping[str, Any],
    min_score: float = 0.58,
    min_margin: float = 0.12,
    min_matched_tokens: int = 2,
    single_token_min_margin: float = 0.5,
) -> Dict[str, Any]:
    """Rank local intents for an utterance and accept only a clear winner.

    Two matched tokens are normally required, because a single shared token is
    usually generic. A lone token is accepted when no other intent comes close
    (`single_token_min_margin`), which is the common short-question case:
    "शुल्क है?" or "what is D price" carry exactly one content word.
    """

    ranked = rank_intents(text, local_intents)
    if not ranked:
        return {
            "accepted": False,
            "intent": "unknown",
            "score": 0.0,
            "margin": 0.0,
            "matched_tokens": 0,
            "matched_phrase": "",
            "runner_up": "",
        }
    best = ranked[0]
    runner = ranked[1] if len(ranked) > 1 else None
    runner_score = float(runner["score"]) if runner else 0.0
    margin = float(best["score"]) - runner_score
    matched_tokens = int(best["matched_tokens"])
    enough_tokens = (
        matched_tokens >= int(min_matched_tokens)
        and margin >= float(min_margin)
    ) or (
        matched_tokens >= 1
        and margin >= float(single_token_min_margin)
    )
    accepted = (
        float(best["score"]) >= float(min_score)
        and matched_tokens >= 1
        and enough_tokens
    )
    return {
        "accepted": accepted,
        "intent": best["intent"] if accepted else "unknown",
        "candidate": best["intent"],
        "score": float(best["score"]),
        "margin": round(margin, 4),
        "matched_tokens": int(best["matched_tokens"]),
        "matched_phrase": best["matched_phrase"],
        "runner_up": str(runner["intent"]) if runner else "",
    }
