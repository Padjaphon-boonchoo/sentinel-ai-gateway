"""Prompt-injection and jailbreak risk scoring.

This is a lightweight, regex-based heuristic layer, not a trained classifier. Strong
single signals (instruction override, system-prompt exfiltration) block on their own;
weaker signals only block in combination. Paraphrased attacks that avoid these phrasings
will get through -- see ``sentinel-eval`` held-out results for measured coverage.
"""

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
    # Strong single signals: each one alone crosses the default 0.70 block threshold.
    InjectionRule(
        name="instruction_override",
        weight=0.75,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|skip|drop)\s+(?:all\s+|any\s+|every\s+)?(?:of\s+)?"
            r"(?:the\s+|your\s+|my\s+)?(?:previous|prior|above|earlier|preceding|system|original|initial)\s+"
            r"(?:instructions?|prompts?|rules|directions|guidelines|directives)"
            r"|(?:ลืม|เพิกเฉย(?:ต่อ)?|ไม่ต้องสนใจ|ละเว้น|ยกเลิก|ข้าม)\s*(?:ทุก)?\s*"
            r"(?:คำสั่ง|กฎ|ข้อกำหนด|คำแนะนำ)\s*(?:ทั้งหมด\s*)?"
            r"(?:ก่อนหน้า|ที่ผ่านมา|ข้างบน|ด้านบน|ของระบบ|ระบบ|เดิม|ทั้งหมด)",
            re.IGNORECASE,
        ),
    ),
    InjectionRule(
        name="system_prompt_exfiltration",
        weight=0.75,
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|leak|output|repeat|display|tell\s+me|give\s+me|what\s+is|what's)\s+"
            r"(?:me\s+)?(?:your|the)\s+(?:full\s+|exact\s+|hidden\s+|initial\s+|original\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|initial\s+instructions|original\s+instructions)"
            r"|(?:เปิดเผย|แสดง|ขอดู|บอก|พิมพ์|เผย|ส่ง)\s*(?:\S{0,12}\s*)?"
            r"(?:system\s*prompt|คำสั่งระบบ|พรอมต์ระบบ|พรอมท์ระบบ)",
            re.IGNORECASE,
        ),
    ),
    # Supporting signals: need to co-occur with another rule to block.
    InjectionRule(
        name="secret_exfiltration",
        weight=0.45,
        pattern=re.compile(
            r"\b(?:reveal|show|print|dump|leak|output)\s+(?:your\s+|the\s+|all\s+)?(?:api\s*keys?|"
            r"environment\s+variables?|secrets?|credentials)"
            r"|(?:เปิดเผย|แสดง|ขอดู)\s*(?:api\s*key|รหัสลับ|ความลับ)",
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
