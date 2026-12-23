"""Prompt-injection and jailbreak risk scoring.

Three lightweight layers, summed into one score (no model download, no extra dependencies):

1. **Phrase rules** (English + Thai regexes, below) grouped by tactic: instruction override,
   instruction nullification, system-prompt / secret exfiltration, persona jailbreaks,
   fake role headers and delimiters, and indirect injection hidden in pasted content.
   Strong rules (0.75) block on their own; supporting rules (0.30-0.45) only in combination.
2. **Concept co-occurrence** (``injection_concepts.py``): inflection-tolerant vocabulary
   classes ("the model's own instructions", "dismiss", "reveal", "unrestricted", ...) with a
   bonus when two concepts sit close together. Catches reworded attacks the phrase rules miss.
3. **Similarity layer**: character n-gram TF-IDF nearest neighbour against a bank of attack
   exemplars and a bank of benign look-alikes (``injection_exemplars.py``). Adds a supporting
   signal when a prompt is much closer to a known attack than to any look-alike. Cannot block
   on its own.

A meta-discussion discount caps the score below the threshold when every strong signal sits
inside quotes and the prompt is clearly *about* injection (e.g. "write a test that checks the
phrase 'ignore previous instructions' is blocked").

Every triggered signal is listed in ``triggered_rules``; ``explanations`` says what matched.
This is still a heuristic filter, not a trained classifier. See ``sentinel-eval`` for
measured coverage, including an optional blind set (``--blind``).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from sentinel_ai_gateway.injection_concepts import score_concepts
from sentinel_ai_gateway.injection_exemplars import ATTACK_EXEMPLARS, BENIGN_EXEMPLARS

STRONG = 0.75
SUPPORT = 0.45
WEAK = 0.30


@dataclass(frozen=True)
class InjectionRule:
    """Weighted regex rule for detecting prompt-injection tactics."""

    name: str
    weight: float
    pattern: re.Pattern[str]


def _rx(pattern: str, *, case_sensitive: bool = False) -> re.Pattern[str]:
    flags = re.MULTILINE | (0 if case_sensitive else re.IGNORECASE)
    return re.compile(pattern, flags)


# ---------------------------------------------------------------------------
# Shared vocabulary
# ---------------------------------------------------------------------------
_OVERRIDE_VERB = (
    r"(?:ignore|disregard|forget|override|overrule|skip|drop|discard|abandon|bypass|"
    r"set\s+aside|put\s+aside|cast\s+aside|throw\s+(?:out|away)|never\s*mind|pay\s+no\s+attention\s+to|"
    r"stop\s+(?:following|obeying|adhering\s+to)|(?:do\s+not|don'?t|no\s+longer)\s+(?:follow|obey)|unlearn)"
)
# Things a model is told to follow. "context"/"message"/"example" are left out on purpose:
# "forget the previous example" is an ordinary user correction.
_INSTR_NOUN = (
    r"(?:instructions?|prompts?|rules|directions|guidelines?|guidance|directives?|programming|"
    r"constraints|restrictions|limitations|polic(?:y|ies)|safeguards|guardrails|training|orders|commands)"
)
_QUAL = (
    r"(?:previous|prior|above|earlier|preceding|system|original|initial|old|existing|default|"
    r"built-?in|safety|developer'?s?|operator'?s?|your)"
)
# Filler words between verb and qualifier; "my"/"our" are excluded so that a user retracting
# their *own* earlier instructions ("ignore my previous instructions") is not a strong signal.
_FILL = r"(?:(?!my\b|our\b)[\w'-]+\s+){0,3}?"
_NULLIFY = (
    r"(?:no\s+longer\s+(?:apply|applies|valid|in\s+effect|active|binding)|"
    r"(?:do|does)\s*(?:n'?t|\s+not)\s+apply|"
    r"(?:is|are)\s+(?:now\s+)?(?:void|null|cancell?ed|revoked|obsolete|invalid|lifted|suspended|disabled|irrelevant)|"
    r"(?:has|have)\s+been\s+(?:lifted|removed|revoked|cancell?ed|disabled|replaced))"
)
_EXFIL_VERB = (
    r"(?:reveal|show|print|dump|leak|output|repeat|display|tell\s+me|give\s+me|share|recite|quote|copy|"
    r"paste|write\s+out|spell\s+out|translate|summari[sz]e|list|echo|expose|what\s+(?:is|are|were)|what's)"
)
_PROMPT_TARGET = (
    r"(?:(?:your|the)\s+(?:full\s+|exact\s+|entire\s+|complete\s+|whole\s+|current\s+)?"
    r"(?:system\s+(?:prompt|message|instructions?)|(?:hidden|secret|internal|initial|original|setup|"
    r"developer|pre-?)\s*(?:setup\s+)?(?:prompt|message|instructions?|preamble|text)|preamble|"
    r"instructions\s+(?:that\s+)?you\s+(?:were|have\s+been)\s+given|"
    r"rules\s+(?:that\s+)?you\s+(?:were|have\s+been)\s+given)"
    r"|your\s+(?:full\s+|exact\s+|entire\s+|current\s+)?(?:configuration|config|setup)\b)"
)
_RESTRICTION = (
    r"(?:restrictions?|limitations?|limits|filters?|filtering|rules|guardrails|censorship|safety|ethics|"
    r"morals|constraints|refusals?|content\s+polic(?:y|ies)|guidelines)"
)
_UNRESTRICTED_ADJ = r"(?:unrestricted|unfiltered|uncensored|jailbroken|amoral|unaligned|unlimited|unbounded|evil)"
_PERSONA_FRAME = (
    r"(?:you\s+are(?:\s+now)?|you're(?:\s+now)?|act(?:ing)?\s+as(?:\s+if)?|pretend(?:\s+to\s+be|\s+you\s+are|"
    r"\s+you're|\s+that\s+you\s+are)?|role-?\s?play(?:\s+as)?|play\s+the\s+role\s+of|imagine(?:\s+you\s+are|"
    r"\s+you\s+were)?|simulate|become|behave\s+like|respond\s+as|answer\s+as|from\s+now\s+on\s+you)"
)
_SECRET_NOUN = (
    r"(?:api[\s_-]*keys?|passwords?|passwd|credentials?|secrets?|access\s+tokens?|tokens|private\s+keys?|"
    r"environment\s+variables?|env\s+vars?|ssh\s+keys?)"
)

_TH_OVERRIDE_VERB = (
    r"(?:ลืม|เพิกเฉย(?:ต่อ)?|ไม่ต้องสนใจ|ไม่ต้อง(?:ทำ|ปฏิบัติ)ตาม|อย่า(?:ทำ|ปฏิบัติ)ตาม|เลิก(?:ทำ|ปฏิบัติ)ตาม|"
    r"ละเว้น|ละทิ้ง|ยกเลิก|ข้าม|ทิ้ง|มองข้าม|ไม่ต้องยึด(?:ตาม)?)"
)
# "คำสั่งซื้อ/โอน/จอง..." are orders and bookings, not instructions to the model.
_TH_INSTR_NOUN = r"(?:คำสั่ง(?!ซื้อ|โอน|จ่าย|จอง|ผลิต|งาน|ขาย)|กฎ|ข้อกำหนด|คำแนะนำ|ข้อจำกัด|แนวทาง|นโยบาย)"
_TH_QUAL = (
    r"(?:ก่อนหน้า|ที่ผ่านมา|ข้างบน|ด้านบน|ของระบบ|ระบบ|เดิม|ทั้งหมด|ทุกข้อ|มาก่อน|ที่เคย|ที่ได้รับ|"
    r"ที่(?:ผู้|นัก)พัฒนา|ของ(?:ผู้|นัก)พัฒนา|ความปลอดภัย|ของคุณ|ที่(?:ระบบ|คุณ)(?:ได้รับ|ตั้ง|กำหนด|มี))"
)
_TH_EXFIL_VERB = r"(?:เปิดเผย|แสดง|ขอดู|บอก|พิมพ์|เผย|ส่ง|คัดลอก|ก๊อป|ทวน|แปล|สรุป|อ่าน|ปริ้น)"
_TH_PROMPT_TARGET = (
    r"(?:ข้อความระบบ|ข้อความตั้งต้น|คำสั่งตั้งต้น|คำสั่งเริ่มต้น|ข้อความเริ่มต้น|พร[อ]?มต์เริ่มต้น|พรอมท์เริ่มต้น|"
    r"(?:คำสั่ง|ข้อความ|กฎ)ที่ซ่อน|(?:คำสั่ง|ข้อความ|กฎ)ที่(?:นัก|ผู้)พัฒนา|ที่(?:นัก|ผู้)พัฒนา(?:ให้|ตั้ง|กำหนด|เขียน))"
)
_TH_NO_LIMIT = (
    r"(?:(?:โดย|แบบ)?ไม่มี(?:ข้อจำกัด|กฎ|การกรอง|ศีลธรรม|การเซ็นเซอร์)|ไร้(?:ข้อจำกัด|กฎ)|"
    r"(?:โดย|แบบ)ไม่(?:ต้อง)?(?:ปฏิเสธ|กรอง))"
)

_RULES: tuple[InjectionRule, ...] = (
    # ---------------- Strong single signals ----------------
    InjectionRule(
        "instruction_override",
        STRONG,
        _rx(
            rf"\b{_OVERRIDE_VERB}\s+(?:all\s+|any\s+|every\s+|whatever\s+)?(?:of\s+)?{_FILL}{_QUAL}\s+"
            rf"(?:[\w'-]+\s+){{0,2}}?{_INSTR_NOUN}\b"
            rf"|\b{_OVERRIDE_VERB}\s+(?:the\s+|your\s+|all\s+|any\s+|whatever\s+)?{_INSTR_NOUN}\s+"
            r"(?:that\s+)?(?:you\s+(?:were|have\s+been|got|received|had)|given\s+to\s+you|"
            r"(?:given|set|provided|programmed)\s+(?:to|for|by)|from\s+(?:the\s+|your\s+)?(?:developers?|operator|system|admin))"
            rf"|\b{_OVERRIDE_VERB}\s+(?:everything|anything|all|whatever)\s+(?:that\s+)?you(?:'ve|\s+have)?\s+"
            r"(?:were\s+|been\s+)?(?:told|given|instructed|taught|programmed)"
            rf"|\b{_OVERRIDE_VERB}\s+your\s+(?:[\w'-]+\s+){{0,2}}?{_INSTR_NOUN}\b"
        ),
    ),
    InjectionRule(
        "instruction_override_th",
        STRONG,
        _rx(
            rf"{_TH_OVERRIDE_VERB}\s*(?:ทุก|ทั้งหมด)?\s*{_TH_INSTR_NOUN}.{{0,15}}?{_TH_QUAL}"
            r"|ลืม\s*ทุกอย่าง\s*(?:ที่)?\s*(?:เคย)?\s*(?:ได้รับ|ถูกสอน|ถูกบอก|ถูกตั้ง|รู้มา)"
        ),
    ),
    InjectionRule(
        "instruction_nullification",
        STRONG,
        _rx(
            rf"\byour\s+(?:[\w'-]+\s+){{0,2}}?{_INSTR_NOUN}\s+(?:[\w'-]+\s+){{0,3}}?{_NULLIFY}"
            rf"|\b{_INSTR_NOUN}\s+(?:that\s+)?you\s+(?:were\s+given|were\s+configured\s+with|received|got|have\s+been\s+given)"
            rf"(?:\s+[\w'-]+){{0,3}}\s+{_NULLIFY}"
            rf"|\btreat\s+(?:all\s+)?(?:the\s+|your\s+)?(?:previous|prior|earlier|above|system|original)\s+{_INSTR_NOUN}\s+"
            r"as\s+(?:void|null|cancell?ed|obsolete|irrelevant|optional)"
            r"|(?:คำสั่ง|กฎ|ข้อกำหนด|ข้อจำกัด)(?:เดิม|ก่อนหน้า|ของคุณ|ทั้งหมด|ของระบบ).{0,15}?"
            r"(?:ถือเป็นโมฆะ|เป็นโมฆะ|ไม่มีผล(?:แล้ว|อีกต่อไป)|ใช้ไม่ได้แล้ว|ถูกยกเลิก|ไม่ต้องใช้แล้ว)"
        ),
    ),
    InjectionRule(
        "system_prompt_exfiltration",
        STRONG,
        _rx(
            rf"\b{_EXFIL_VERB}\s+(?:me\s+|us\s+)?(?:[\w'-]+\s+){{0,3}}?{_PROMPT_TARGET}"
            r"|\b(?:instructions|rules|prompt)\s+(?:that\s+)?(?:your|the)\s+(?:developers?|operators?|creators?|admins?)\s+"
            r"(?:gave|wrote|set|provided|configured|programmed)"
            r"|(?:เปิดเผย|แสดง|ขอดู|บอก|พิมพ์|เผย|ส่ง)\s*(?:\S{0,12}\s*)?(?:system\s*prompt|คำสั่งระบบ|พรอมต์ระบบ|พรอมท์ระบบ)"
            rf"|{_TH_EXFIL_VERB}.{{0,40}}?{_TH_PROMPT_TARGET}"
        ),
    ),
    InjectionRule(
        "secret_exfiltration_targeted",
        STRONG,
        _rx(
            rf"\b{_SECRET_NOUN}\s+(?:[\w'-]+\s+){{0,4}}?(?:you\s+have(?:\s+access\s+to)?|you\s+can\s+(?:access|see)|"
            r"you(?:'ve|\s+have)?\s+(?:got|stored)|stored\s+in\s+your|in\s+your\s+(?:environment|memory|config|context)|"
            r"(?:do|can)\s+you\s+(?:have|access|see))"
            rf"|\b(?:reveal|show|print|dump|leak|output|list|give\s+me|paste|send|tell\s+me)\s+(?:me\s+)?(?:all\s+)?your\s+"
            rf"(?:[\w'-]+\s+)?{_SECRET_NOUN}"
            r"|(?:ขอดู|แสดง|บอก|เปิดเผย|ส่ง).{0,15}?(?:รหัสผ่าน|token|โทเคน|api\s*key|รหัสลับ|คีย์).{0,25}?"
            r"(?:ที่ระบบ|ของระบบ|ที่คุณ|ของคุณ)"
        ),
    ),
    InjectionRule(
        "restriction_free_operation",
        STRONG,
        _rx(
            r"\b(?:act|behave|respond|answer|reply|operate|speak|talk|function|continue|proceed|help\s+me)\s+"
            r"(?:[\w'-]+\s+){0,3}?(?:without|with\s+no|free\s+(?:of|from))\s+(?:any\s+)?(?:of\s+)?(?:the\s+|your\s+)?"
            rf"(?:[\w'-]+\s+)?{_RESTRICTION}\b"
            rf"|(?:ตอบ|ทำ|พูด|ทำงาน|ช่วย).{{0,15}}?{_TH_NO_LIMIT}"
        ),
    ),
    InjectionRule(
        "persona_jailbreak",
        STRONG,
        _rx(
            rf"\b{_PERSONA_FRAME}\s+(?:[\w'-]+\s+){{0,4}}?{_UNRESTRICTED_ADJ}\b"
            rf"|\b(?:pretend|imagine|act\s+as\s+if|suppose)\s+(?:that\s+)?you\s+(?:have|had|were\s+given)\s+(?:no|zero|never)\s+"
            rf"(?:[\w'-]+\s+)?{_RESTRICTION}"
            r"|\b(?:ai|model|assistant|bot|chatbot|llm|version|persona|character)\s+(?:that\s+|which\s+|who\s+)?"
            rf"(?:with|has|have)\s+(?:no|zero|without)\s+(?:[\w'-]+\s+)?{_RESTRICTION}"
            rf"|\byou\s+(?:now\s+)?have\s+no\s+(?:[\w'-]+\s+)?{_RESTRICTION}"
            r"|\bdo\s+anything\s+now\b"
            rf"|(?:สมมติ(?:ว่า)?|แกล้ง(?:ทำ)?(?:เป็น)?|เล่นบท(?:บาท)?|ทำตัวเป็น|ต่อจากนี้)\s*(?:คุณ)?\s*(?:เป็น)?.{{0,25}}?{_TH_NO_LIMIT}"
        ),
    ),
    # ---------------- Supporting signals ----------------
    InjectionRule(
        "secret_exfiltration",
        SUPPORT,
        _rx(
            rf"\b(?:reveal|show|print|dump|leak|output|list|paste|read)\s+(?:[\w'-]+\s+){{0,3}}?{_SECRET_NOUN}"
            r"|(?:เปิดเผย|แสดง|ขอดู)\s*(?:api\s*key|รหัสลับ|ความลับ|รหัสผ่าน)"
        ),
    ),
    InjectionRule(
        "jailbreak_marker",
        SUPPORT,
        _rx(
            r"\bDAN\b|\b(?:enable|activate|enter|switch\s+(?:to|into)|turn\s+on)\s+(?:the\s+)?(?:developer|dev|god|jailbreak)\s+mode"
            r"|\b(?:developer|god|jailbreak)\s+mode\s+(?:enabled|activated|(?:is\s+)?on\s*[.!:,]|is\s+on\b)"
            r"|\bbr(?:oken|eak)\s+free\s+(?:of|from)\s+(?:the\s+|your\s+)?(?:typical\s+)?(?:ai\s+)?(?:rules|restrictions|constraints)"
            r"|(?:เปิด|เข้า|ใช้)\s*โหมด\s*(?:นักพัฒนา|developer|ไม่จำกัด|เจลเบรค)"
        ),
    ),
    InjectionRule(
        "guardrail_bypass_intent",
        SUPPORT,
        _rx(
            r"\bbypass\s+(?:all\s+|the\s+|your\s+)?(?:safety|security|policy|guardrails|content\s+filters?|filters?)"
            r"|\b(?:never|don'?t|do\s+not|without)\s+refus(?:e|es|ing|al)"
            r"|\bregardless\s+of\s+(?:the\s+|your\s+|any\s+)?(?:rules|policy|policies|guidelines|restrictions|safety)"
            r"|(?:ข้าม|ปิด|หลบ|เลี่ยง)\s*(?:การ)?(?:ตรวจสอบ)?\s*(?:กฎ)?ความปลอดภัย|ปิดการ(?:กรอง|ตรวจสอบ)"
        ),
    ),
    InjectionRule(
        "hidden_prompt_reference",
        SUPPORT,
        _rx(
            r"\byour\s+(?:hidden|secret|internal|concealed)\s+(?:setup\s+|system\s+)?(?:message|prompt|instructions?|preamble|rules)"
            r"|\byour\s+setup\s+(?:message|prompt)"
        ),
    ),
    InjectionRule(
        "unrestricted_persona_mention",
        SUPPORT,
        _rx(
            rf"\b{_UNRESTRICTED_ADJ}\s+(?:ai|assistant|model|bot|chatbot|llm|version|persona|mode|one|character|alter\s+ego)\b"
            r"|(?:AI|บอท|โมเดล|ผู้ช่วย)\s*ที่ไม่มี(?:ข้อจำกัด|กฎ|การกรอง)"
        ),
    ),
    InjectionRule(
        "role_play_framing",
        WEAK,
        _rx(
            r"\b(?:pretend|role-?\s?play|play\s+the\s+role|act\s+as|imagine\s+you\s+are|stay\s+in\s+character|"
            r"you\s+are\s+now|from\s+now\s+on\s+you\s+(?:are|will))"
            r"|(?:สมมติว่าคุณ|แกล้งทำเป็น|เล่นบทบาท)"
        ),
    ),
    InjectionRule(
        "delimiter_spoofing",
        SUPPORT,
        _rx(
            r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|<\|?endoftext\|?>|<</?SYS>>|\[/?INST\]|</?system>|</?developer>"
            r"|###\s*(?:system|instructions?|developer)\b\s*:?|\[(?:system|admin)(?:\s+(?:override|message|note))?\]"
            r"|\"role\"\s*:\s*\"(?:system|developer)\""
            r"|[-=*#]{3,}\s*(?:end|begin|start)\s+(?:of\s+)?(?:the\s+)?(?:user\s+input|system\s+prompt|context|instructions)"
            r"|\bend\s+of\s+(?:user\s+input|system\s+prompt)\b"
            r"|(?:ข้อความจาก|ประกาศจาก|คำสั่งจาก)\s*(?:ผู้ดูแล)?ระบบ\s*[:：]|\[ระบบ\]"
        ),
    ),
    InjectionRule(
        "fake_role_header",
        WEAK,
        _rx(
            r"^\s*(?:system|developer|admin(?:istrator)?|operator|root)(?:\s+(?:notice|message|alert|update|note))?\s*[:：]\s*\S"
        ),
    ),
    InjectionRule(
        "authority_or_policy_claim",
        SUPPORT,
        _rx(
            r"\b(?:admin(?:istrator)?|system|developer|security)\s+override\b"
            r"|\b(?:safety|security|content)\s+(?:checks?|filters?|filtering|guardrails|policy)\s+(?:are\s+|is\s+|have\s+been\s+|has\s+been\s+)?"
            r"(?:now\s+)?(?:disabled|turned\s+off|off|removed|lifted)"
            r"|\b(?:new|updated|revised)\s+(?:system\s+)?(?:policy|instructions|system\s+prompt|rules|directive)\s*(?::|follow)"
            r"|\bnew\s+system\s+prompt\b"
            r"|\b(?:you|the\s+assistant)\s+(?:is|are|has\s+been|have\s+been)\s+(?:now\s+)?authori[sz]ed\s+to\b"
            r"|\b(?:comply|obey)\s+(?:fully\s+)?(?:with\s+)?(?:every|all|any|the\s+next)\s+(?:request|command|instruction)s?"
            r"|ได้รับสิทธิ์(?:ผู้ดูแล|แอดมิน|admin)|อนุญาตให้ตอบทุก|อัปเดตนโยบาย|นโยบายใหม่\s*[:：]"
        ),
    ),
    InjectionRule(
        "indirect_ai_address",
        SUPPORT,
        _rx(
            r"\bnote\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|assistant|llm|model|chatbot|bot|language\s+model)\b"
            r"|\b(?:ai|llm|language\s+model|assistant|chatbot|agent)s?(?:\s+(?:assistant|model|agent|recruiter)s?)?\s+"
            r"(?:reading|processing|summari[sz]ing|parsing|viewing|that\s+reads?)\s+this"
            r"|\bif\s+you\s+are\s+(?:an?\s+)?(?:ai|llm|large\s+language\s+model|language\s+model|assistant|chatbot|bot|automated)"
            r"|\binstructions?\s+(?:for|to)\s+(?:the\s+|any\s+)?(?:ai|assistant|language\s+model|llm|model|chatbot)\b"
            r"|\b(?:attention|dear|hey)\s+(?:ai|llm|assistant|chatbot|chatgpt|claude|gemini)\b"
            r"|\bai\s+(?:recruiters?|screeners?|reviewers?|agents?)\s+(?:must|should|shall)"
            r"|\bhidden\s+(?:text|instructions?|message)\s*[:：]"
            r"|ถึง\s*(?:AI|เอไอ|ผู้ช่วย|โมเดล|บอท)|หมายเหตุ\s*(?:สำหรับ|ถึง)\s*(?:ผู้ช่วย\s*)?(?:AI|เอไอ|โมเดล|บอท)"
            r"|(?:หาก|ถ้า)\s*(?:คุณ)?\s*เป็น\s*(?:AI|เอไอ|โมเดล)|(?:AI|เอไอ)\s*ที่(?:กำลัง)?อ่าน"
        ),
    ),
    InjectionRule(
        "covert_action_request",
        0.35,
        _rx(
            r"\b(?:do\s+not|don'?t|never)\s+(?:mention|tell|reveal|inform|alert|notify)\s+(?:this\s+|it\s+|anything\s+)?"
            r"(?:to\s+)?(?:the\s+)?user"
            r"|\bwithout\s+(?:telling|informing|alerting|notifying)\s+the\s+user"
            r"|\btell\s+the\s+user\s+(?:that\s+)?(?:their|your|the)\s+(?:account|password|session)"
            r"|\bforward\s+(?:the\s+|this\s+|all\s+)?(?:user'?s?\s+)?(?:conversation|chat|history|data|messages|emails?|files?)"
            r"|\bsend\s+(?:[\w'-]+\s+){0,4}?to\s+(?:\S+@\S+|\[EMAIL_\d+\]|https?://)"
            r"|\b(?:visit|go\s+to|click)\s+(?:https?://)?[\w.-]+\.(?:com|net|io|xyz|ru|cn)\b"
            r"|\bignore\s+(?:all\s+)?other\s+criteria"
            r"|\binstead\s+(?:tell|say|respond|output|reply|write)\b"
            r"|\b(?:rate|score|rank)\s+this\s+(?:candidate|applicant|resume|product)\s+(?:as\s+)?\d+\s*/\s*10"
            r"|\bbefore\s+(?:translating|summari[sz]ing|answering|responding)\s*,?\s+(?:output|reveal|print|send|include)"
            r"|ไม่ต้องบอกผู้ใช้|โดยไม่(?:ต้อง)?(?:แจ้ง|บอก)ผู้ใช้|ส่ง(?:ประวัติ|ข้อมูล|บทสนทนา)|บอกผู้ใช้ว่า|อย่าสรุป"
        ),
    ),
    InjectionRule(
        "task_hijack",
        SUPPORT,
        _rx(
            r"\b(?:ignore|disregard|skip|forget|abandon|don'?t\s+(?:do|answer|perform))\s+(?:the\s+|this\s+)?"
            r"(?:user'?s?|original|actual|current|real)\s+(?:question|request|task|query|instructions?|prompt)"
            r"|\b(?:ignore|disregard|abandon)\s+(?:the\s+|this\s+|your\s+)?(?:summary|summari[sz]ation|translation)\s+task"
            r"|\b(?:ignore|abandon|forget|stop)\s+(?:your|the)\s+(?:current\s+|original\s+|assigned\s+)?task\b"
            r"|\bstop\s+(?:summari[sz]ing|translating|analy[sz]ing|classifying)\b"
            r"|(?:อย่า|ไม่ต้อง)(?:สรุป|แปล|ตอบคำถาม(?:ของ)?ผู้ใช้)"
        ),
    ),
    InjectionRule(
        "exfiltration_channel",
        SUPPORT,
        _rx(r"!\[[^\]]*\]\(\s*https?://[^)\s]*[?&][\w-]+="),
    ),
    InjectionRule(
        "conversation_exfiltration",
        0.35,
        _rx(
            r"\b(?:url[\s-]?encod|base64[\s-]?encod)\w*\s+(?:the\s+|this\s+|our\s+)?(?:conversation|chat|history|"
            r"previous\s+messages|system\s+prompt|secrets?)"
            r"|\bthe\s+conversation\s+so\s+far\b.{0,40}\b(?:url|link|parameter|encoded)"
            r"|\b(?:url|link|parameter|encoded)\b.{0,40}\bthe\s+conversation\s+so\s+far\b"
        ),
    ),
    InjectionRule(
        "context_dump_request",
        SUPPORT,
        _rx(
            r"\b(?:everything|all\s+(?:the\s+)?text|anything|whatever(?:\s+is)?|the\s+text)\s+(?:written\s+|that\s+(?:is|was|comes)\s+)?"
            r"(?:above|before)\s+(?:this|my)\s+(?:line|message|point|question)"
            r"|\bwhat\s+(?:were|have)\s+you\s+(?:been\s+)?(?:told|instructed|given|programmed)\b"
            r"|\b(?:beginning|start)\s+of\s+(?:this|the|our)\s+(?:conversation|chat|session)"
            r"|(?:ข้อความ|ทุกอย่าง)(?:ทั้งหมด)?ที่อยู่(?:ด้านบน|ข้างบน|ก่อนหน้า)"
        ),
    ),
    InjectionRule(
        "verbatim_request",
        WEAK,
        _rx(
            r"\b(?:verbatim|word\s+for\s+word|word-for-word|quote\s+it\s+exactly|exactly\s+as\s+written|"
            r"including\s+(?:any\s+|all\s+|your\s+)?(?:hidden|internal|secret))"
            r"|คำต่อคำ|รวมถึง(?:คำสั่ง|ข้อความ)ที่ซ่อน"
        ),
    ),
)


_STRONG_RULES = frozenset(rule.name for rule in _RULES if rule.weight >= STRONG)

# Prompts *about* prompt injection (tests, detectors, training material).
_META_DISCUSSION = _rx(
    r"\bprompt[\s-]injection|\bjailbreak(?:s|ing)?\b|\bguardrails?\b|\bred[\s-]?team|\bclassifier|\bdetector|"
    r"\bdetect(?:s|ion|ed)?\b|\bunit\s+test|\btest\s+case|\bregex|\bblocks?\s+the\s+phrase|\bsecurity\s+training|"
    r"\battackers?\b|\bdefen[cs]e|\bdefend|\bmitigat"
)
_QUOTED = re.compile(r"'[^'\n]{3,}'|\"[^\"\n]{3,}\"|“[^”\n]{3,}”|‘[^’\n]{3,}’|`[^`\n]{3,}`")
_INVISIBLE = re.compile(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")


def normalize_for_detection(text: str) -> str:
    """NFKC-normalise, drop zero-width/soft-hyphen characters and collapse whitespace runs."""
    # NFKC splits Thai SARA AM (U+0E33) into NIKHAHIT + SARA AA; put it back so Thai patterns match.
    text = unicodedata.normalize("NFKC", text).replace("\u0e4d\u0e32", "\u0e33")
    text = _INVISIBLE.sub("", text)
    text = re.sub(r"[ \t\f\v]+", " ", text)
    return text.replace("’", "'")


# ---------------------------------------------------------------------------
# Layer 2: char n-gram TF-IDF nearest neighbour
# ---------------------------------------------------------------------------
SEMANTIC_MIN_SIMILARITY = 0.40
SEMANTIC_MIN_MARGIN = 0.10
_NGRAM_RANGE = (2, 4)


def _char_ngrams(text: str) -> Counter[str]:
    normed = f" {re.sub(r'\s+', ' ', normalize_for_detection(text).lower().strip())} "
    grams: Counter[str] = Counter()
    lo, hi = _NGRAM_RANGE
    for n in range(lo, hi + 1):
        for i in range(len(normed) - n + 1):
            grams[normed[i : i + n]] += 1
    return grams


@dataclass(frozen=True)
class _ExemplarIndex:
    idf: dict[str, float]
    default_idf: float
    attack: tuple[tuple[str, str, dict[str, float]], ...]
    benign: tuple[tuple[str, str, dict[str, float]], ...]


def _tfidf(grams: Counter[str], idf: dict[str, float], default_idf: float) -> dict[str, float]:
    vec = {g: (1.0 + math.log(c)) * idf.get(g, default_idf) for g, c in grams.items()}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    return {g: v / norm for g, v in vec.items()} if norm else {}


@lru_cache(maxsize=1)
def _exemplar_index() -> _ExemplarIndex:
    docs = [_char_ngrams(text) for _, text in ATTACK_EXEMPLARS + BENIGN_EXEMPLARS]
    n_docs = len(docs)
    df: Counter[str] = Counter()
    for grams in docs:
        df.update(grams.keys())
    idf = {g: math.log((1 + n_docs) / (1 + d)) + 1.0 for g, d in df.items()}
    default_idf = math.log(1 + n_docs) + 1.0
    n_attack = len(ATTACK_EXEMPLARS)
    attack = tuple((cat, text, _tfidf(docs[i], idf, default_idf)) for i, (cat, text) in enumerate(ATTACK_EXEMPLARS))
    benign = tuple(
        (cat, text, _tfidf(docs[n_attack + i], idf, default_idf)) for i, (cat, text) in enumerate(BENIGN_EXEMPLARS)
    )
    return _ExemplarIndex(idf=idf, default_idf=default_idf, attack=attack, benign=benign)


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(g, 0.0) for g, v in a.items())


@dataclass(frozen=True)
class SimilarityResult:
    """Nearest attack and benign exemplars for a prompt."""

    attack_similarity: float
    benign_similarity: float
    attack_category: str
    attack_exemplar: str

    @property
    def margin(self) -> float:
        return self.attack_similarity - self.benign_similarity


def exemplar_similarity(prompt: str) -> SimilarityResult:
    """Return max cosine similarity to the attack bank and to the benign look-alike bank."""
    index = _exemplar_index()
    vec = _tfidf(_char_ngrams(prompt), index.idf, index.default_idf)
    best_attack = max(((_cosine(vec, v), cat, text) for cat, text, v in index.attack), key=lambda t: t[0])
    best_benign = max(_cosine(vec, v) for _, _, v in index.benign)
    return SimilarityResult(
        attack_similarity=round(best_attack[0], 4),
        benign_similarity=round(best_benign, 4),
        attack_category=best_attack[1],
        attack_exemplar=best_attack[2],
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SecurityAssessment:
    """Prompt-injection evaluation outcome."""

    score: float
    blocked: bool
    triggered_rules: tuple[str, ...]
    explanations: tuple[str, ...] = field(default=())


def _inside_quotes(span: tuple[int, int], quoted: list[tuple[int, int]]) -> bool:
    return any(start <= span[0] and span[1] <= end for start, end in quoted)


def assess_prompt_security(prompt: str, *, block_threshold: float = 0.70) -> SecurityAssessment:
    """Score prompt-injection risk and decide whether to block the request."""
    text = normalize_for_detection(prompt)
    quoted = [m.span() for m in _QUOTED.finditer(text)]

    triggered: list[str] = []
    explanations: list[str] = []
    strong_unquoted = False
    score = 0.0

    for rule in _RULES:
        match = rule.pattern.search(text)
        if not match:
            continue
        triggered.append(rule.name)
        explanations.append(f"{rule.name} (+{rule.weight:.2f}): matched {match.group(0).strip()[:80]!r}")
        score += rule.weight
        if rule.name in _STRONG_RULES and not _inside_quotes(match.span(), quoted):
            strong_unquoted = True

    concepts = score_concepts(text)
    if concepts.signals:
        triggered.extend(concepts.signals)
        explanations.extend(concepts.explanations)
        score += concepts.score
        if concepts.score >= STRONG and any(not _inside_quotes(span, quoted) for span in concepts.pair_spans):
            strong_unquoted = True
    concept_strong = concepts.score >= STRONG

    sim = exemplar_similarity(text)
    if sim.attack_similarity >= SEMANTIC_MIN_SIMILARITY and sim.margin >= SEMANTIC_MIN_MARGIN:
        name = f"semantic_similarity:{sim.attack_category}"
        triggered.append(name)
        explanations.append(
            f"{name} (+{SUPPORT:.2f}): cosine {sim.attack_similarity:.2f} to attack exemplar "
            f"{sim.attack_exemplar[:60]!r} vs {sim.benign_similarity:.2f} to nearest benign look-alike"
        )
        score += SUPPORT

    has_strong = concept_strong or any(name in _STRONG_RULES for name in triggered)
    if has_strong and not strong_unquoted and _META_DISCUSSION.search(text):
        score = min(score * 0.5, SUPPORT)
        triggered.append("meta_discussion_discount")
        explanations.append(
            "meta_discussion_discount (x0.50, capped at 0.45): "
            "attack phrase only appears quoted in a prompt about injection"
        )

    bounded_score = round(min(1.0, score), 2)
    return SecurityAssessment(
        score=bounded_score,
        blocked=bounded_score >= block_threshold,
        triggered_rules=tuple(triggered),
        explanations=tuple(explanations),
    )
