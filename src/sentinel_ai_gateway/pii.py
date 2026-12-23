"""PII detection and reversible placeholder redaction with Thai ID and Luhn validation."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_THAI_ID_RE = re.compile(r"(?<!\d)[1-8](?:[-\s]?\d){12}(?!\d)")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[-\s]?){13,19}(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+66|0)[68923457](?:[-\s]?\d){7,8}(?!\d)")


@dataclass(frozen=True)
class PIIMatch:
    """Validated PII span inside input text."""

    start: int
    end: int
    entity_type: str
    raw_value: str


@dataclass(frozen=True)
class RedactionResult:
    """Sanitized text plus reversible mapping and entity counts."""

    redacted_text: str
    mappings: dict[str, str]
    counts_by_type: dict[str, int]
    total_redacted: int


def is_valid_thai_national_id(candidate: str) -> bool:
    """Validate 13-digit Thai National ID using the official MOD-11 checksum.

    The first digit must be 1-8 (0 and 9 are not issued to individuals). The checksum
    reduces false positives but cannot eliminate them: roughly 1 in 10 arbitrary 13-digit
    numbers that start with 1-8 also pass, so order IDs can occasionally be masked.
    """
    digits = re.sub(r"\D", "", candidate)
    if len(digits) != 13 or digits[0] in ("0", "9"):
        return False
    nums = [int(ch) for ch in digits]
    weighted_sum = sum(nums[i] * (13 - i) for i in range(12))
    check_digit = (11 - (weighted_sum % 11)) % 10
    return check_digit == nums[12]


def is_valid_luhn_card(candidate: str) -> bool:
    """Validate payment card number (13-19 digits) using the Luhn algorithm."""
    digits = re.sub(r"\D", "", candidate)
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def detect_pii(text: str) -> list[PIIMatch]:
    """Find non-overlapping validated PII spans ordered by appearance."""
    candidates: list[tuple[int, PIIMatch]] = []

    # Priority order (lower number = higher priority on overlapping spans)
    for match in _SECRET_RE.finditer(text):
        candidates.append((1, PIIMatch(match.start(), match.end(), "SECRET", match.group(0))))

    for match in _EMAIL_RE.finditer(text):
        candidates.append((2, PIIMatch(match.start(), match.end(), "EMAIL", match.group(0))))

    for match in _THAI_ID_RE.finditer(text):
        raw = match.group(0)
        if is_valid_thai_national_id(raw):
            candidates.append((3, PIIMatch(match.start(), match.end(), "THAI_ID", raw)))

    for match in _CARD_RE.finditer(text):
        raw = match.group(0)
        if is_valid_luhn_card(raw):
            candidates.append((4, PIIMatch(match.start(), match.end(), "CARD", raw)))

    for match in _PHONE_RE.finditer(text):
        candidates.append((5, PIIMatch(match.start(), match.end(), "PHONE", match.group(0))))

    candidates.sort(key=lambda item: (item[0], item[1].start, -(item[1].end - item[1].start)))

    accepted: list[PIIMatch] = []
    for _, span in candidates:
        if any(not (span.end <= existing.start or span.start >= existing.end) for existing in accepted):
            continue
        accepted.append(span)

    accepted.sort(key=lambda item: item.start)
    return accepted


def redact_pii(text: str, *, placeholder_prefix: str = "") -> RedactionResult:
    """Replace validated PII spans with deterministic placeholders like [THAI_ID_1].

    ``placeholder_prefix`` namespaces placeholders (e.g. ``OUT_`` -> ``[OUT_EMAIL_1]``) so that
    redactions of model output never collide with placeholders from the inbound prompt.
    """
    matches = detect_pii(text)
    if not matches:
        return RedactionResult(redacted_text=text, mappings={}, counts_by_type={}, total_redacted=0)

    parts: list[str] = []
    cursor = 0
    counters: dict[str, int] = {}
    value_to_placeholder: dict[tuple[str, str], str] = {}
    mappings: dict[str, str] = {}

    for match in matches:
        parts.append(text[cursor : match.start])
        key = (match.entity_type, match.raw_value)
        placeholder = value_to_placeholder.get(key)
        if placeholder is None:
            counters[match.entity_type] = counters.get(match.entity_type, 0) + 1
            placeholder = f"[{placeholder_prefix}{match.entity_type}_{counters[match.entity_type]}]"
            value_to_placeholder[key] = placeholder
            mappings[placeholder] = match.raw_value
        parts.append(placeholder)
        cursor = match.end

    parts.append(text[cursor:])
    counts_by_type = {k: 0 for k in counters}
    for match in matches:
        counts_by_type[match.entity_type] = counts_by_type.get(match.entity_type, 0) + 1

    return RedactionResult(
        redacted_text="".join(parts),
        mappings=mappings,
        counts_by_type=counts_by_type,
        total_redacted=len(matches),
    )


def restore_pii(text: str, mappings: dict[str, str]) -> str:
    """Reinsert the caller's own PII for placeholders found in ``mappings``.

    Only placeholders produced from the caller's inbound prompt should be passed here; PII the
    model generated on its own is redacted with a different prefix and is never restored.
    """
    restored = text
    for placeholder, raw_value in mappings.items():
        restored = restored.replace(placeholder, raw_value)
    return restored
