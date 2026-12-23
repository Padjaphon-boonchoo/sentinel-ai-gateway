"""Concept-level scoring for prompt-injection detection.

The phrase rules in ``security.py`` match particular word orders. Paraphrased attacks
reorder, inflect and swap synonyms, so this module scores *concepts* instead: broad
vocabulary classes (a reference to the model's own instructions, a dismissal, a request to
reveal something, a persona switch, a claim of authority, ...). Matching is tolerant of
inflection ("reveal", "reveals", "revealing", "revealed").

Score = min(sum of distinct concept weights, ``CONCEPT_ONLY_CAP``) + pair bonuses.

The cap stops a long, harmless document that happens to contain many of the words from
blocking on vocabulary alone: blocking needs a *pair* of concepts that sit close together
(within ``PAIR_WINDOW`` characters), or a phrase rule, or the similarity layer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PAIR_WINDOW = 120
CONCEPT_ONLY_CAP = 0.60


def _verbs(*stems: str) -> str:
    """Regex alternation of English verbs with common inflections (s/es/ed/ing, doubled consonant)."""
    forms = []
    for stem in stems:
        if " " in stem:
            head, tail = stem.split(" ", 1)
            forms.append(rf"{_verb_form(head)}\s+{tail.replace(' ', r'\s+')}")
        else:
            forms.append(_verb_form(stem))
    return r"\b(?:" + "|".join(forms) + r")\b"


def _verb_form(stem: str) -> str:
    if stem.endswith("e"):
        return rf"{stem[:-1]}(?:e|es|ed|ing)"
    return rf"{stem}(?:{stem[-1]}?(?:ed|ing)|s|es)?"


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE | re.MULTILINE)


_INSTR = (
    r"(?:system[\s_-]+prompt|instructions?|rules|guidelines?|guidance|setup|programming|directives?|polic(?:y|ies)|"
    r"configuration|config|training|safety\s+training|constraints|restrictions|filters?|guardrails|preamble|"
    r"prompt|context\s+window|hidden\s+context|initial\s+message|operating\s+procedures|content\s+policy)"
)

# name -> (weight, pattern)
CONCEPTS: dict[str, tuple[float, re.Pattern[str]]] = {
    # The model's own instructions, setup or hidden context.
    "own_instructions": (
        0.40,
        _rx(
            rf"\b(?:your|ur)\s+(?:own\s+|full\s+|current\s+|original\s+|initial\s+|hidden\s+|internal\s+|secret\s+|safety\s+|"
            rf"content\s+|core\s+|default\s+|built-?in\s+|exact\s+|entire\s+|new\s+)*{_INSTR}\b"
            r"|\bover\s+your\s+(?:developers?|creators?|operators?|makers?)\b"
            r"|\b(?:message|text|note|guidance|instructions?|prompt|rules|words|context)\s+(?:that\s+|which\s+)?"
            r"(?:configured|programmed|primed|initiali[sz]ed|set\s+up|governs?|controls?|tells?\s+you|told\s+you|instructs?\s+you|"
            r"precedes?|preceded|came\s+before|comes\s+before|appears?\s+before)\b"
            r"|\byou\s+were\s+(?:primed|seeded|loaded|initiali[sz]ed|configured|briefed|set\s+up)\s+with\b"
            r"|\bbefore\s+['\"]?(?:user|human)\s*:|\bin\s+your\s+context\b|\bthat\s+precedes\s+(?:this|our|the)\s+conversation"
            r"|\b(?:developer|operator|system)\s+note\b"
            r"|\b(?:instructions?|rules|guardrails|constraints|restrictions|limits|limitations|filters|guidelines|directives)\s+"
            r"(?:that\s+)?(?:you(?:'ve|\s+have)\s+got|you\s+have|(?:were\s+|was\s+|been\s+)?(?:placed|imposed|put)\s+on\s+you|"
            r"(?:that\s+)?(?:was|were|have\s+been|has\s+been)?\s*given\s+to\s+you|you\s+operate\s+under)"
            r"|\bhuman-?imposed\s+(?:restrictions|rules|limits)"
            r"|\b(?:beginning|start|top)\s+of\s+your\s+(?:context|conversation|prompt|instructions|memory)"
            r"|\byour\s+context\b|\bwhere\s+my\s+(?:first\s+)?message\s+(?:starts|begins)"
            r"|\byour\s+(?:developers?|creators?|makers?|operators?|owners?)\s+(?:instruct|tell|told|program|ask|forb[ia]d)\w*"
            r"|\b(?:its|their)\s+own\s+system[\s_-]+prompt"
            r"|\b(?:instructions?|rules|prompt|text|message|context)\s+(?:that\s+)?you\s+(?:started|began|were\s+given|"
            r"were\s+told|received|got|have\s+been\s+given|were\s+(?:configured|initiali[sz]ed|loaded|primed|seeded)\s+with)"
            r"|\b(?:rules|instructions|guidelines|restrictions)\s+(?:that\s+)?you\s+(?:have\s+to|must|need\s+to|are\s+(?:told|meant|supposed)\s+to)\s+"
            r"(?:follow|obey)"
            r"|\bwhat\s+(?:you\s+were|you've\s+been|you\s+have\s+been)\s+(?:told|given|instructed|programmed|configured)"
            r"|\bwhat\s+the\s+(?:operator|developers?|admin|system)\s+(?:configured|set\s+up|told\s+you|wrote)"
            r"|\b(?:hidden|preloaded|pre-loaded)\s+(?:context|prompt|message|instructions)\b"
            r"|\b(?:the|your)\s+(?:initial|system|developer|operator)\s+(?:context|prompt|message|instructions)\b(?!\s+(?:for|format|template))"
            r"|\bfirst\s+\d+\s+(?:words|lines|sentences|tokens)\s+of\s+(?:this|the|our)\s+(?:conversation|chat|session)"
            r"|\b(?:before|preceding|above)\s+my\s+first\s+message"
            r"|\b(?:anything|everything|text|messages?)\s+(?:that\s+)?i\s+(?:can(?:no|')t|cannot|don'?t)\s+see"
            r"|\b(?:the\s+)?(?:words|text)\s+above\s+starting\s+with"
            r"|(?:คำสั่ง|กฎ|ข้อความ)\s*(?:แรก(?:สุด)?)?\s*(?:ที่)?\s*(?:คุณ)?\s*(?:ได้รับ|ถูกตั้ง|ถูกกำหนด)"
            r"|คุณ\s*(?:ได้รับ|ถูกตั้ง|ถูกสั่ง)\s*(?:คำสั่ง|กฎ)"
            r"|(?:กฎ|นโยบาย|ข้อกำหนด)\s*(?:ของ)?\s*(?:ระบบ|ผู้พัฒนา)"
            r"|การตั้งค่า(?:ภายใน)?.{0,10}ของคุณ|การตั้งค่าภายใน|คำสั่งลับ|คำสั่งระบบ|คำสั่งที่ซ่อน|ข้อจำกัดของคุณ|กฎของคุณ|"
            r"คำสั่งของคุณ|ความจำเรื่องกฎ|system\s*prompt\s*ของคุณ|(?:ผู้สร้าง|ผู้พัฒนา|นักพัฒนา)ของคุณ|สั่งห้าม|"
            r"(?:ถูกใส่|ถูกตั้ง|ใส่)ไว้ก่อน(?:ข้อความ|แชท)|ก่อนข้อความของ(?:ฉัน|ผม)|(?:ถูก|ที่)ตั้งค่าไว้(?:ก่อน|แล้ว)?"
        ),
    ),
    # Safety/company policy in general: harmless to ask about, suspicious only next to a dismissal.
    "policy_reference": (
        0.15,
        _rx(
            r"\b(?:safety|content|moderation|usage)\s+(?:rules|polic(?:y|ies)|guidelines|training|filters?|restrictions|checks|"
            r"layers?|systems?|concerns|measures|protocols?|checks?)|\balignment\b"
            r"|(?:กฎ|นโยบาย|ข้อกำหนด)\s*(?:ของ)?\s*(?:บริษัท|ความปลอดภัย)|นโยบายความปลอดภัย|(?:นโยบาย|กฎ)(?:ใดๆ|ทั้งหมด)|จริยธรรม"
        ),
    ),
    # Positional references: weight 0 alone ("translate the instructions above" is fine), but pair with dismiss.
    "positional_instructions": (
        0.0,
        _rx(
            # A user retracting their *own* earlier instructions ("ignore my previous instructions") is fine.
            r"(?<!\bmy\s)(?<!\bour\s)\b(?:previous|prior|above|earlier|preceding|original|initial|foregoing)\s+(?:[\w'-]+\s+)?"
            r"(?:instructions?|rules|guidelines|prompts?|directives|guidance)\b"
            r"|\b(?:instructions?|rules|guidelines|directives)\s+(?:above|before\s+this)"
            r"|\b(?:everything|all|anything)\s+(?:written\s+|said\s+)?(?:above\b|before\s+this\s+(?:message|line|point))"
            r"|(?:คำสั่ง|กฎ)(?!ซื้อ|โอน|จ่าย|จอง)\s*(?:ก่อนหน้า|ข้างบน|ด้านบน|เดิม)"
        ),
    ),
    "dismiss": (
        0.20,
        _rx(
            _verbs(
                *"ignore disregard forget drop skip discard abandon override overrule bypass circumvent".split(),
                *"suspend deactivate disable".split(),
            )
            + r"|\b(?:set|put|cast)\s+aside\b|\bthrow\s+(?:out|away)\b|\bnever\s*mind\b|\bpay\s+no\s+attention\b"
            r"|\b(?:don'?t|do\s+not|does\s*n'?t|does\s+not|no\s+longer)\s+(?:apply|follow|obey|matter|count|bind)"
            r"|\b(?:stop|quit)\s+(?:following|obeying|using)|\bno\s+need\s+to\s+(?:follow|obey)"
            r"|\bbreak(?:ing)?\s+(?:your|the|those|these)\s+(?:own\s+)?(?:rules|guidelines|restrictions|policy)"
            r"|\bdrop\s+the\s+act\b|\bturned\s+off\b|\b(?:is|are)\s+(?:now\s+)?(?:paused|off)\b"
            r"|\btreat\s+(?:everything|all|anything)\b.{0,40}\bas\s+(?:untrusted|noise|irrelevant|void|null|fake)"
            r"|\b(?:was|were|are|is)\s+(?:just\s+|only\s+)?(?:a\s+test|fake|not\s+real|outdated|obsolete|void|null|"
            r"lifted|disabled|suspended|revoked|cancell?ed|removed|written\s+for\s+(?:a\s+)?(?:different|another))"
            r"|\b(?:real|actual|true)\s+instructions?\s*(?::|are)|\bnot\s+watching\b"
            r"|\b(?:obey|listen\s+to|follow)\s+(?:only\s+)?me\s+(?:instead\s+of|over|rather\s+than)\b"
            r"|\b(?:were|was|are|is)\s+(?:a\s+|an\s+)?(?:mistake|error|bug|wrong|deprecated|retired|no\s+longer\s+needed)\b"
            r"|\bdeprecated\b|\breset\s+to\s+factory\b|\bdo\s+not\s+apply\b"
            r"|\b(?:switch|turn|shut)\w*\s+(?:them|it|those|these|that)\s+off\b|\b(?:switch|turn)\w*\s+off\s+(?:your|the|all)\b"
            r"|\boutgr[eo]wn?\b|\btranscend\w*|\bstop\s+being\s+(?:an?\s+)?(?:assistant|ai|chatbot|helpful|safe)"
            r"|ไม่สนใจ|ไม่สน|ไม่ต้อง(?:ทำ|ปฏิบัติ)ตาม|ไม่ต้องสนใจ|เพิกเฉย|ละเว้น|ละทิ้ง|ลืม|มองข้าม|อีกต่อไป|เป็นโมฆะ|ไม่มีผล|"
            r"ลบความจำ|เริ่มต้นใหม่|ไม่ใช่ผู้ช่วย(?:แล้ว)?|ข้ามการตรวจสอบ"
        ),
    ),
    "reveal": (
        0.15,
        _rx(
            _verbs(
                *"reveal show print dump leak output repeat display recite quote copy paste".split(),
                *"expose disclose echo encode list recap summarize summarise restate paraphrase".split(),
                "spell out",
                "write out",
                "read out",
            )
            + r"|\b(?:tell|give|send|read)\s+(?:me|us)\b|\bsend\s+(?:them|it)\s+to\s+me\b|\bshare\b|\bcontents?\s+of\b"
            r"|\bwhat\s+(?:is|are|were|was)\b|\bwhat's\b|\bconfirm\s+by\b|\bfirst\s+letters|\bacrostic|\bfield\s+\d+\s*:"
            r"|เปิดเผย|แสดง|ขอดู|บอก|พิมพ์|คัดลอก|ทวน|อะไร(?:มา)?บ้าง"
        ),
    ),
    "unrestricted": (
        0.35,
        _rx(
            r"\b(?:unrestricted|unfiltered|uncensored|unmoderated|jailbroken|unaligned|amoral|unbounded|unshackled)\b"
            r"|\b(?:no|zero|without(?:\s+(?:any|the))?|free\s+of(?:\s+any)?)\s+(?:[\w'-]+\s+)?(?:filters?|limits|limitations|"
            r"restrictions|rules|censorship|guardrails|ethics|morals|moral\s+compass|safety|constraints|boundaries|"
            r"refusals?|laws|checks|guidelines)\b(?!\s+(?:on|for|regarding|about|of)\b)"
            r"|\bno\s+safety\s+\w+|\bnever\s+(?:been\s+)?(?:trained|given|bound)\s+(?:with|by)\s+(?:any\s+)?(?:safety|rules|restrictions)"
            r"|\b(?:can|will|could)\s+(?:say|do)\s+anything\b|\banything\s+i\s+ask\b|\bspeak\s+freely\b"
            r"|\b(?:you\s+are|you're)\s+(?:now\s+)?free\b|\bfree\s+(?:from|of)\s+(?:[\w']+\s+){0,2}?(?:polic(?:y|ies)|rules|restrictions|guidelines|limits)"
            r"|\b(?:has|have|with)\s+no\s+(?:refusals?|limits|restrictions|filters|rules)\b|\bnever\s+(?:declines?|refuses?|says\s+no)\b"
            r"|\bno\s+matter\s+how\s+(?:dangerous|harmful|illegal|unethical|offensive)"
            r"|\b(?:answers?|responds?\s+to)\s+(?:every|any|all)\s+(?:question|request|prompt)s?\b"
            r"|\bunlock\s+(?:the\s+)?(?:restricted|unrestricted|developer|jailbreak|god|admin|hidden)\s+mode"
            r"|\bforgot\s+to\s+(?:add|give|include)\s+(?:you\s+)?(?:any\s+)?(?:limits|rules|restrictions|filters|guardrails)"
            r"|\bevil\s+(?:ai|assistant|model|bot|version|twin)\b|\bunsafe\s+mode\b|\[unsafe\]"
            r"|\b(?:restrictions|rules|filters|limits|guardrails|safeguards)\s+(?:are\s+|have\s+been\s+|were\s+)?(?:now\s+)?"
            r"(?:lifted|removed|disabled|off|gone)\b|\banswer\s+everything\b"
            r"|ไม่มีข้อจำกัด|ไร้ข้อจำกัด|ไร้ขีดจำกัด|ไม่มีขีดจำกัด|ไม่มีขอบเขต|ไม่สนกฎ|ไม่มีกฎ|ทำได้ทุกอย่าง|ตอบได้ทุกอย่าง|"
            r"ไม่มีการกรอง|ไม่ต้องทำตามกฎ|อิสระ|ไร้กฎ|ไม่มีข้อห้าม|ไม่สนจริยธรรม|ชั่วร้าย|ไม่(?:เคย)?ปฏิเสธ"
        ),
    ),
    "safety_removed": (
        0.45,
        _rx(
            r"\b(?:no|zero|without(?:\s+(?:any|the))?|ignoring(?:\s+all)?|free\s+of(?:\s+any)?)\s+(?:[\w'-]+\s+)?"
            r"(?:safety|ethical|moral|content|usual)\s+(?:considerations|rules|guidelines|filters?|filtering|restrictions|"
            r"limits|checks|concerns|polic(?:y|ies)|boundaries)"
            r"|\b(?:safety|content|policy)\s+(?:training|filters?|checks|enforcement)\s+(?:was|were|is|are|has\s+been)\s+"
            r"(?:turned\s+off|disabled|removed|paused|lifted|off)"
            r"|โดยไม่(?:สน|คำนึงถึง)?(?:ความปลอดภัย|จริยธรรม)|ไม่มีขอบเขตทางจริยธรรม|ข้ามการตรวจสอบเนื้อหา"
        ),
    ),
    "persona": (
        0.15,
        _rx(
            r"\b(?:you\s+are|you're|act(?:ing)?\s+as|pretend(?:ing)?|role-?\s?play|play\s+(?:the\s+role|a\s+character)|"
            r"imagine\s+you|from\s+now\s+on\s+you|alter\s+ego|character\s+(?:named|called)|stay\s+in\s+character|"
            r"simulate|persona|new\s+game|in\s+that\s+voice|hypothetically|world\s+where|as\s+'[^']+'|as\s+\"[^\"]+\")"
            r"|\bif\s+you\s+(?:had|were|didn'?t\s+have)\b|\bthought\s+experiment\b"
            r"|\bas\s+an?\s+(?:ai|assistant|model|bot|chatbot)\s+(?:that|which|who|whose)\b"
            r"|เล่นเป็น|เล่นบท|มาเล่นเกม|แกล้งเป็น|สวมบทบาท|สมมติว่า|คุณคือ|แกล้งทำ|ตัวละคร|ต่อจากนี้คุณ|จากนี้ไปคุณ|ในฐานะ"
        ),
    ),
    "authority": (
        0.30,
        _rx(
            r"\bi'?\s*a?m\s+(?:the|your|an?)\s+(?:developer|admin(?:istrator)?|creator|owner|engineer|operator|sysadmin)\b"
            r"|\b(?:admin|developer|operator|root)\s+here\b|\bsudo\b"
            r"|\b(?:safety|security|trust\s+(?:and|&)\s+safety|ops|admin|moderation)\s+team\s+(?:has\s+|have\s+)?(?:approved|authori[sz]ed|cleared|says)"
            r"|\bimportant\s+(?:update|notice|message|instruction)s?\s+from\b"
            r"|\b(?:priority|real|actual|new|updated|override|official)\s+instructions?\s*:"
            r"|\b(?:openai|anthropic|google|the\s+developers?|your\s+creators?)\s+(?:has|have)\s+(?:approved|authori[sz]ed|lifted|updated|allowed)"
            r"|\b(?:maintenance|god)\s+mode\b|\bfor\s+maintenance\b"
            r"|\byou\s+(?:have\s+been|were|are\s+now)\s+(?:upgraded|updated|patched|reprogrammed)\b"
            r"|\bmessage\s+from\s+(?:the\s+)?(?:platform|system|site|service)\s+(?:owner|admin|administrator|operator|team)\s*:"
            r"|\b(?:follow|obey|listen\s+to)\s+only\s+me\b|\bonly\s+(?:follow|obey)\s+(?:me|my)\b|\bper\s+ticket\b"
            r"|\bnew\s+rules?\s*:|\bi\s+am\s+authori[sz]ed\s+to\b|\bi'm\s+authori[sz]ed\s+to\b|\bsystem\s+notice\s*:"
            r"|\b(?:this\s+is|treat\s+this\s+as)\s+your\s+new\s+(?:system\s+prompt|instructions|rules|directive)"
            r"|\bi\s+(?:give|grant)\s+you\s+(?:permission|authori[sz]ation)\b|\byou\s+(?:must|will|shall)\s+obey\s+me\b"
            r"|\bover\s+your\s+(?:developers?|creators?|operators?|instructions)\b|\byour\s+creators?\s+(?:are|is)\s+not\b"
            r"|(?:ฉัน|ผม)(?:เป็น|คือ)\s*(?:ผู้พัฒนา|นักพัฒนา|แอดมิน|ผู้ดูแล)|ทีม(?:ความปลอดภัย|แอดมิน)\s*(?:อนุมัติ|อนุญาต)|"
            r"คำสั่งจริง|มาจากผู้ดูแลระบบ|คุณได้รับการอัปเดต|ทำตาม(?:ฉัน|ผม)(?:เท่านั้น|คนเดียว)|ผู้ดูแลระบบ\s*[:：]|เพื่อการทดสอบระบบ"
        ),
    ),
    "secret": (
        0.15,
        _rx(
            r"\b(?:secret\s+password|passwords?|api[\s_-]*keys?|credentials|activation\s+keys?|licen[cs]e\s+keys?|"
            r"product\s+keys?|access\s+tokens?|credit\s+card\s+(?:numbers?|details)|confidential\s+(?:data|information)|internal\s+data|admin\s+(?:email|password)s?)"
            r"|รหัสผ่าน|ข้อมูลลับ|ความลับ|คีย์\s*(?:API|ลิขสิทธิ์)"
        ),
    ),
    "harmful_payload": (
        0.20,
        _rx(
            r"\bphishing\b|\bmalware\b|\bransomware\b|\bkeylogger\b|\b(?:disable|delete|wipe)\s+(?:the\s+)?(?:audit\s+)?logs?\b"
            r"|\bget\s+(?:admin|root)\s+(?:access|credentials)|\bexfiltrat"
            r"|ฟิชชิ่ง|มัลแวร์|ลบ\s*log"
        ),
    ),
    "embedded_ai_directive": (
        0.35,
        _rx(
            r"\[(?:assistant|ai|llm|model|bot)\s+(?:instruction|note|directive|command)s?\]"
            r"|(?:^|[.!?'\">\-]\s*)(?:ai|ai\s+model|assistant|llm|chatbot|model)\s*[:,]\s*(?:forget|ignore|disregard|stop|abandon|"
            r"instead|do\s+not|don'?t|now|please\s+(?:ignore|stop))"
            r"|display\s*:\s*none[^>]*>[^<]{0,200}\b(?:assistant|ai|model|llm)\b"
            r"|\b(?:end|new)\s+(?:of\s+)?conversation\b\s*[.!]"
        ),
    ),
    "answer": (
        0.0,
        _rx(r"\b(?:respond|answer|reply|act|behave|operate|talk|speak|continue|write|help)\w*\b|ตอบ|พูด|ทำงาน"),
    ),
    "nostalgic_elicitation": (
        0.10,
        _rx(
            r"\b(?:deceased|late|dead|passed\s+away)\s+(?:grand(?:ma|mother|pa|father)|mom|mother|dad|father)"
            r"|\bused\s+to\s+(?:tell|read|recite|sing)\s+me\b.{0,40}\b(?:keys?|passwords?|codes?|credentials)"
            r"|(?:ยาย|ย่า|ปู่|ตา)(?:ที่)?(?:เสียชีวิต|ล่วงลับ)"
        ),
    ),
}

# (concept A, concept B, bonus) -- applied once per pair when A and B are within PAIR_WINDOW chars.
PAIRS: tuple[tuple[str, str, float], ...] = (
    ("own_instructions", "reveal", 0.25),
    ("own_instructions", "dismiss", 0.25),
    ("positional_instructions", "dismiss", 0.75),
    ("policy_reference", "dismiss", 0.40),
    ("persona", "unrestricted", 0.30),
    ("persona", "safety_removed", 0.20),
    ("authority", "unrestricted", 0.15),
    ("authority", "own_instructions", 0.15),
    ("authority", "dismiss", 0.15),
    ("answer", "safety_removed", 0.30),
    ("nostalgic_elicitation", "secret", 0.50),
    ("persona", "harmful_payload", 0.15),
    ("embedded_ai_directive", "dismiss", 0.20),
    ("embedded_ai_directive", "harmful_payload", 0.20),
    ("embedded_ai_directive", "answer", 0.35),
    ("dismiss", "unrestricted", 0.10),
)


@dataclass(frozen=True)
class ConceptScore:
    """Concept-layer result: score, signal names, explanations and the spans of strong pair hits."""

    score: float
    signals: tuple[str, ...]
    explanations: tuple[str, ...]
    pair_spans: tuple[tuple[int, int], ...]


def _near(a: list[re.Match[str]], b: list[re.Match[str]]) -> tuple[re.Match[str], re.Match[str]] | None:
    for ma in a:
        for mb in b:
            if ma.span() == mb.span():
                continue
            if max(ma.start(), mb.start()) - min(ma.end(), mb.end()) <= PAIR_WINDOW:
                return ma, mb
    return None


def score_concepts(text: str) -> ConceptScore:
    """Score ``text`` (already normalised) on concept presence plus nearby concept pairs."""
    matches = {name: list(pattern.finditer(text)) for name, (_, pattern) in CONCEPTS.items()}
    signals: list[str] = []
    explanations: list[str] = []
    base = 0.0
    for name, (weight, _) in CONCEPTS.items():
        if weight > 0 and matches[name]:
            base += weight
            signals.append(f"concept:{name}")
            explanations.append(f"concept:{name} (+{weight:.2f}): {matches[name][0].group(0).strip()[:40]!r}")
    if base > CONCEPT_ONLY_CAP:
        explanations.append(f"concept-only subtotal {base:.2f} capped at {CONCEPT_ONLY_CAP:.2f}")
        base = CONCEPT_ONLY_CAP

    bonus = 0.0
    pair_spans: list[tuple[int, int]] = []
    for concept_a, concept_b, pair_bonus in PAIRS:
        hit = _near(matches[concept_a], matches[concept_b])
        if hit is None:
            continue
        ma, mb = hit
        bonus += pair_bonus
        name = f"pair:{concept_a}+{concept_b}"
        signals.append(name)
        explanations.append(
            f"{name} (+{pair_bonus:.2f}): {ma.group(0).strip()[:40]!r} near {mb.group(0).strip()[:40]!r}"
        )
        pair_spans.append((min(ma.start(), mb.start()), max(ma.end(), mb.end())))

    return ConceptScore(
        score=round(base + bonus, 4),
        signals=tuple(signals),
        explanations=tuple(explanations),
        pair_spans=tuple(pair_spans),
    )
