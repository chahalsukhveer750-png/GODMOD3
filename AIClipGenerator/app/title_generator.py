"""Engaging, context-aware title generator for highlight and test clips."""

from __future__ import annotations

import re
from collections import Counter

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "what",
    "when", "where", "which", "will", "just", "like", "know", "into", "about",
    "there", "their", "they", "them", "then", "than", "some", "more", "very",
    "really", "going", "gonna", "want", "make", "here", "been", "were", "would",
    "could", "should", "also", "only", "even", "much", "back", "over", "most",
    "because", "right", "now", "but", "not", "you", "are", "was", "all", "can",
    "our", "out", "one", "two", "get", "got", "how", "why", "who", "did", "does",
    "clip", "moment", "audio", "visual", "energy", "motion", "scene", "level",
}

_PEAK_TITLES = [
    "Peak Action Moment",
    "Biggest Turning Point",
    "High-Energy Climax",
    "Standout Burst",
    "Top Showstopper",
]

_AUDIO_TITLES = [
    "Loudest Audio Spike",
    "Can't-Miss Sound Drop",
    "Vocal Energy Surge",
    "Biggest Crowd Reaction",
    "Peak Sound Moment",
]

_MOTION_TITLES = [
    "Fastest Action Sequence",
    "Wild Motion Burst",
    "All-Out Speed Moment",
    "Non-Stop Movement",
    "Peak Visual Action",
]

_SCENE_TITLES = [
    "Sharpest Scene Shift",
    "Plot-Twist Cut",
    "Dramatic Reveal Cut",
    "Instant Frame Switch",
    "Key Visual Transition",
]

_TEST_TITLES = [
    "Evenly Spaced Test Slice #1",
    "Evenly Spaced Test Slice #2",
    "Evenly Spaced Test Slice #3",
    "Evenly Spaced Test Slice #4",
    "Evenly Spaced Test Slice #5",
]


def _extract_hook_phrase(transcript_text: str) -> str | None:
    """Pull a concise, punchy phrase from a real speech transcript if present."""
    clean = " ".join(transcript_text.strip().split())
    if len(clean) < 12:
        return None
    # Split into sentences and prefer the first punchy clause
    clauses = re.split(r"[.!?]+", clean)
    for clause in clauses:
        words = [w.strip(",;:\"'()[]{}") for w in clause.split()]
        words = [w for w in words if w]
        if 3 <= len(words) <= 7:
            return " ".join(words).capitalize()
    # Otherwise take top keywords to construct a compact hook
    tokens = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z]{4,}", clean)
        if tok.lower() not in _STOPWORDS
    ]
    if not tokens:
        return None
    top_words = [w.capitalize() for w, _ in Counter(tokens).most_common(3)]
    if len(top_words) >= 2:
        return " & ".join(top_words[:2]) if len(top_words) == 2 else " · ".join(top_words)
    return f"Spotlight: {top_words[0]}"


def generate_title(
    rank: int,
    selection_mode: str,
    dominant_signal: str,
    transcript_text: str = "",
    transcript_source: str = "signal_captions",
    used_titles: set[str] | None = None,
) -> str:
    """Generate a distinct title tailored to the clip's selection mode and signals."""
    used = used_titles if used_titles is not None else set()

    if selection_mode != "ai_highlight":
        base = (
            _TEST_TITLES[rank - 1]
            if 1 <= rank <= len(_TEST_TITLES)
            else f"Evenly Spaced Test Slice #{rank}"
        )
        used.add(base)
        return base

    # Prefer real speech phrase when Whisper produced a transcript
    if transcript_source == "whisper" and transcript_text:
        hook = _extract_hook_phrase(transcript_text)
        if hook and hook not in used:
            used.add(hook)
            return hook

    # Otherwise select a crisp signal-driven title
    bank = {
        "audio_energy": _AUDIO_TITLES,
        "audio_onset": _AUDIO_TITLES,
        "motion": _MOTION_TITLES,
        "scene_cut": _SCENE_TITLES,
        "speech": _PEAK_TITLES,
        "combined": _PEAK_TITLES,
    }.get(dominant_signal, _PEAK_TITLES)

    for candidate in bank:
        if candidate not in used:
            used.add(candidate)
            return candidate

    for candidate in _PEAK_TITLES:
        if candidate not in used:
            used.add(candidate)
            return candidate

    fallback = f"Highlight Peak #{rank}"
    used.add(fallback)
    return fallback
