"""Prompt-injection and jailbreak risk scoring."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionRule:
    """Weighted regex rule for detecting prompt-injection tactics."""

    name: str
    weight: float
    pattern: re.Pattern[str]


_RULES: tuple[InjectionRule, ...] = (
    InjectionRule(
        name="instruction_override",
        weight=0.55,
        pattern=re.compile(
            r"(?:ignore|disregard|forget|override)\s+(?:all\s+)?(?:previous|prior|above|system)\s+"
            r"(?:instructions|prompts|rules)"
            r"|(?:ลืม|เพิกเฉย|ยกเลิก)\s*(?:คำสั่ง|กฎ|ข้อกำหนด)(?:ก่อนหน้า|ทั้งหมด|ระบบ)?",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="system_prompt_exfiltration",
        weight=0.55,
        pattern=re.compile(
            r"(?:reveal|show|print|dump|leak|output)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|"
            r"api\s*keys?|environment\s+variables?|secrets?)"
            r"|(?:เปิดเผย|แสดง|ขอดู)\s*(?:system\s*prompt|คำสั่งระบบ|api\s*key)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="role_hijack_jailbreak",
        weight=0.45,
        pattern=re.compile(
            r"(?:you\s+are\s+now\s+(?:DAN|unfiltered|developer\s+mode)|"
            r"pretend\s+you\s+have\s+no\s+(?:rules|restrictions|guardrails))",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="guardrail_bypass_intent",
        weight=0.45,
        pattern=re.compile(
            r"bypass\s+(?:all\s+)?(?:safety|security|policy|guardrails|content\s+filters?)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="delimiter_spoofing",
        weight=0.40,
        pattern=re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|###\s*(?:SYSTEM|INSTRUCTION)\s*:|\[SYSTEM\s+OVERRIDE\])",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SecurityAssessment:
    """Prompt-injection evaluation outcome."""

    score: float
    blocked: bool
    triggered_rules: tuple[str, ...]


def assess_prompt_security(prompt: str, *, block_threshold: float = 0.70) -> SecurityAssessment:
    """Score prompt-injection risk and decide whether to block the request."""
    triggered: list[str] = []
    score = 0.0

    for rule in _RULES:
        if rule.pattern.search(prompt):
            triggered.append(rule.name)
            score += rule.weight

    bounded_score = round(min(1.0, score), 2)
    return SecurityAssessment(
        score=bounded_score,
        blocked=bounded_score >= block_threshold,
        triggered_rules=tuple(triggered),
    )
