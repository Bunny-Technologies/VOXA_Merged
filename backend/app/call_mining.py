"""Offline call-transcript mining and local answer-rate metrics."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping


_LOCAL_SOURCES = (
    "campaign_local",
    "campaign_faq",
)


def normalize_question(text: Any) -> str:
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^\w\s\u0900-\u097f'-]+", " ", str(text or "").lower()),
    ).strip()


def mine_call_transcripts(
    documents: Iterable[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Cluster non-local customer turns and calculate answered-locally rate."""

    clusters: Counter = Counter()
    examples: Dict[str, str] = {}
    informational_turns = 0
    local_answers = 0

    for document in documents:
        transcript = document.get("transcript") or []
        if not isinstance(transcript, list):
            continue
        for index, turn in enumerate(transcript):
            if not isinstance(turn, Mapping):
                continue
            if str(turn.get("speaker") or "").upper() != "CUSTOMER":
                continue
            text = str(turn.get("text") or "").strip()
            normalized = normalize_question(text)
            if len(normalized.split()) < 2:
                continue
            next_bot = next(
                (
                    item
                    for item in transcript[index + 1 :]
                    if isinstance(item, Mapping)
                    and str(item.get("speaker") or "").upper() == "BOT"
                ),
                None,
            )
            if next_bot is None:
                continue
            informational_turns += 1
            source = str(next_bot.get("source") or "")
            if source.startswith(_LOCAL_SOURCES):
                local_answers += 1
                continue
            # Stable token signature clusters wording variations without an
            # embedding service or cross-campaign data sharing.
            signature = " ".join(sorted(set(normalized.split())))
            clusters[signature] += 1
            examples.setdefault(signature, text)

    unanswered = [
        {
            "cluster_id": str(index),
            "count": count,
            "example": examples[signature],
            "signature": signature,
            "status": "pending_approval",
        }
        for index, (signature, count) in enumerate(
            clusters.most_common(100),
            start=1,
        )
    ]
    rate = (
        1.0
        if informational_turns == 0
        else local_answers / informational_turns
    )
    return {
        "informational_turns": informational_turns,
        "local_answers": local_answers,
        "answered_locally_rate": round(rate, 4),
        "answered_locally_percent": round(rate * 100.0, 2),
        "unanswered_clusters": unanswered,
    }
