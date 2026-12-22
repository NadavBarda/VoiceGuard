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


# ---------------------------------------------------------------------------
# Whisper spoken-form number verbalization, variable-WER augmentation & WER metric
# ---------------------------------------------------------------------------

_ONES: tuple[str, ...] = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS: tuple[str, ...] = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)
_SCALES: tuple[tuple[int, str], ...] = (
    (1_000_000_000, "billion"),
    (1_000_000, "million"),
    (1_000, "thousand"),
)
_CURRENCY_SYMBOLS: dict[str, tuple[str, str]] = {
    "$": ("dollar", "dollars"),
    "£": ("pound", "pounds"),
    "€": ("euro", "euros"),
}
# Leading/trailing punctuation around a numeric core, e.g. "($1,500.00)," -> "(", "$1,500.00", "),"
_NUMERIC_TOKEN_RE = re.compile(
    r"^(?P<pre>[^\w$£€]*)(?P<cur>[$£€]?)(?P<num>\d[\d,]*(?:\.\d+)?)(?P<suffix>[kKmM]?)(?P<post>\W*)$"
)


def _int_to_words(n: int) -> str:
    """Cardinal English words for a non-negative integer (`1500` -> `one thousand five hundred`)."""
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] + ("" if rem == 0 else " " + _ONES[rem])
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        return _ONES[hundreds] + " hundred" + ("" if rem == 0 else " " + _int_to_words(rem))
    for scale, name in _SCALES:
        if n >= scale:
            major, rem = divmod(n, scale)
            return _int_to_words(major) + " " + name + ("" if rem == 0 else " " + _int_to_words(rem))
    return str(n)  # pragma: no cover - unreachable


def _year_to_words(n: int) -> str:
    """Spoken year form (`2025` -> `twenty twenty five`, `2005` -> `two thousand five`)."""
    if 2000 <= n <= 2009:
        return _int_to_words(n)
    high, low = divmod(n, 100)
    if low == 0:
        return _int_to_words(high) + " hundred"
    low_words = _int_to_words(low) if low >= 10 else "oh " + _ONES[low]
    return _int_to_words(high) + " " + low_words


def _digits_to_words(digits: str) -> str:
    """Digit-by-digit reading (`1234` -> `one two three four`), as for phone/account numbers."""
    return " ".join(_ONES[int(d)] for d in digits if d.isdigit())


def _verbalize_numeric(cur: str, num: str, suffix: str) -> str:
    raw = num.replace(",", "")
    has_grouping = "," in num
    multiplier = ""
    if suffix.lower() == "k":
        multiplier = " thousand"
    elif suffix.lower() == "m":
        multiplier = " million"

    if "." in raw:
        whole_str, frac_str = raw.split(".", 1)
        whole = int(whole_str) if whole_str else 0
        if cur and len(frac_str) == 2 and not multiplier:
            unit_sing, unit_plur = _CURRENCY_SYMBOLS[cur]
            words = _int_to_words(whole) + " " + (unit_sing if whole == 1 else unit_plur)
            cents = int(frac_str)
            if cents:
                words += " and " + _int_to_words(cents) + (" cent" if cents == 1 else " cents")
            return words
        words = _int_to_words(whole) + " point " + _digits_to_words(frac_str) + multiplier
    else:
        value = int(raw)
        if cur or multiplier or has_grouping:
            words = _int_to_words(value) + multiplier
        elif len(raw) == 4 and 1900 <= value <= 2099:
            words = _year_to_words(value)
        elif len(raw) >= 4 or raw.startswith("0"):
            # Phone / account / PIN / ZIP style digit strings are read digit by digit.
            words = _digits_to_words(raw)
        else:
            words = _int_to_words(value)

    if cur:
        unit_sing, unit_plur = _CURRENCY_SYMBOLS[cur]
        is_one = words == "one"
        words += " " + (unit_sing if is_one else unit_plur)
    return words


def verbalize_numbers_and_currency(
    text: str,
    prob: float = 0.5,
    rng: random.Random | None = None,
) -> str:
    """Convert numeric / currency tokens to Whisper-style spoken form with probability `prob`.

    Examples: `$500` -> `five hundred dollars`, `1234` -> `one two three four`,
    `2025` -> `twenty twenty five`, `$1,500.50` -> `one thousand five hundred dollars and fifty cents`.
    Surrounding punctuation is preserved so downstream normalization behaves identically.
    Non-numeric tokens are never altered.
    """
    if not text or prob <= 0.0:
        return text
    gen = rng if rng is not None else random.Random(42)
    out: list[str] = []
    for tok in text.split():
        match = _NUMERIC_TOKEN_RE.match(tok)
        if match is None or gen.random() >= prob:
            out.append(tok)
            continue
        spoken = _verbalize_numeric(match.group("cur"), match.group("num"), match.group("suffix"))
        out.append(f"{match.group('pre')}{spoken}{match.group('post')}")
    return " ".join(out)


def apply_asr_noise_variable_wer(
    text: str,
    *,
    wer_min: float = 0.05,
    wer_max: float = 0.20,
    normalize_digits_prob: float = 0.35,
    lowercase: bool = True,
    strip_punctuation: bool = True,
    preserve_speaker_tags: bool = False,
    rng: random.Random | None = None,
) -> tuple[str, float]:
    """Apply ASR noise at a per-call WER sampled uniformly from `[wer_min, wer_max]`.

    Real telephony Whisper error rates vary strongly by call (codec, accent, background
    noise), so training against a single fixed WER under-represents that spread. Numeric
    tokens are first verbalized with probability `normalize_digits_prob` to mimic Whisper's
    inconsistent digit/spoken-number output. Returns `(noisy_text, sampled_wer)`.
    """
    if wer_min < 0.0 or wer_max < 0.0:
        raise ValueError(f"WER bounds must be non-negative, got [{wer_min}, {wer_max}]")
    if wer_min > wer_max:
        raise ValueError(f"wer_min ({wer_min}) must be <= wer_max ({wer_max})")
    if wer_max > 1.0:
        raise ValueError(f"wer_max must be <= 1.0, got {wer_max}")

    gen = rng if rng is not None else random.Random(42)
    sampled_wer = wer_min if wer_min == wer_max else gen.uniform(wer_min, wer_max)
    if not text.strip():
        return text, sampled_wer

    spoken = verbalize_numbers_and_currency(text, prob=normalize_digits_prob, rng=gen)
    noisy = apply_asr_noise(
        spoken,
        lowercase=lowercase,
        strip_punctuation=strip_punctuation,
        wer=sampled_wer,
        preserve_speaker_tags=preserve_speaker_tags,
        rng=gen,
    )
    return noisy, sampled_wer


def _normalize_for_wer(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in text.split():
        if _SPEAKER_PREFIX_RE.match(raw):
            # Speaker tags are diarization metadata, not spoken words.
            continue
        for tok in _PUNCT_RE.sub(" ", raw.lower()).split():
            tok = tok.strip("'")
            if tok:
                tokens.append(tok)
    return tokens


def _levenshtein_words(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r_tok in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_tok in enumerate(hyp, start=1):
            cost = 0 if r_tok == h_tok else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """Word error rate after lower-casing and stripping punctuation & speaker tags.

    Uses `jiwer.wer` when installed and a pure-Python word-level Levenshtein fallback
    otherwise (both give identical numbers on the normalized token sequences). An empty
    reference yields `0.0` for an empty hypothesis and `1.0` otherwise.
    """
    ref_tokens = _normalize_for_wer(reference)
    hyp_tokens = _normalize_for_wer(hypothesis)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    if not hyp_tokens:
        return 1.0
    try:
        import jiwer
    except ImportError:
        return _levenshtein_words(ref_tokens, hyp_tokens) / len(ref_tokens)
    return float(jiwer.wer(" ".join(ref_tokens), " ".join(hyp_tokens)))
