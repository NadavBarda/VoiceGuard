"""Telephony / Whisper ASR noise simulation for training augmentation and stress testing."""

from __future__ import annotations

import random
import re

_PUNCT_RE = re.compile(r"[^\w\s']")
_SPEAKER_PREFIX_RE = re.compile(r"(?i)^(caller|receiver):$")

# Realistic telephony ASR fillers and frequent misheard substitutions
_ASR_FILLERS: tuple[str, ...] = ("uh", "um", "like", "you know", "yeah", "okay")
_HOMOPHONE_SUBS: dict[str, tuple[str, ...]] = {
    "security": ("securities", "secure it", "secretly"),
    "social": ("special", "so shall"),
    "number": ("numbers", "member"),
    "account": ("accounts", "a count"),
    "refund": ("re fund", "refound", "repaid"),
    "card": ("car", "cart", "guard"),
    "gift": ("give", "gifts"),
    "virus": ("various", "wires"),
    "malware": ("mail where", "mall wear"),
    "verify": ("very fine", "clarify"),
    "suspended": ("suspense", "expended"),
    "warrant": ("warren", "want"),
    "arrest": ("a rest", "address"),
    "scam": ("scan", "spam"),
    "fraud": ("broad", "frog"),
    "insurance": ("in sure", "ensuring"),
    "delivery": ("deliver", "the livery"),
    "package": ("packages", "back age"),
    "computer": ("commuter", "computers"),
    "immediately": ("a media lee", "right away"),
    "confirm": ("conform", "con firm"),
}


def apply_asr_noise(
    text: str,
    *,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    wer: float = 0.10,
    preserve_speaker_tags: bool = False,
    rng: random.Random | None = None,
) -> str:
    """Simulate Whisper / telephony ASR degradation (casing, punctuation, WER perturbations).

    Perturbations operate at the word level with approximate word-error rate `wer`,
    split across deletions (45%), substitutions (40%, preferring telephony confusions),
    and filler insertions (15%).
    """
    if not text.strip():
        return text

    gen = rng if rng is not None else random.Random(42)
    tokens = text.strip().split()
    out: list[str] = []

    for tok in tokens:
        if _SPEAKER_PREFIX_RE.match(tok):
            if preserve_speaker_tags:
                out.append(tok.lower() if lowercase else tok)
            continue

        clean = tok.lower() if lowercase else tok
        if strip_punctuation:
            clean = _PUNCT_RE.sub("", clean)
        if not clean:
            continue

        if wer > 0.0 and gen.random() < wer:
            op = gen.random()
            if op < 0.45:
                # Word deletion
                continue
            elif op < 0.85:
                # Word substitution (homophone/confusion if known, else truncated/generic token)
                key = clean.lower()
                if key in _HOMOPHONE_SUBS:
                    sub = gen.choice(_HOMOPHONE_SUBS[key])
                elif len(clean) > 4:
                    sub = clean[:-1]
                else:
                    sub = gen.choice(("the", "a", "uh", "that", "it"))
                out.append(sub)
            else:
                # Filler insertion before token
                out.append(gen.choice(_ASR_FILLERS))
                out.append(clean)
        else:
            out.append(clean)

    # Never collapse a non-empty string completely to empty
    if not out:
        fallback = text.lower() if lowercase else text
        return _PUNCT_RE.sub("", fallback).strip() or text.strip()
    return " ".join(out)
