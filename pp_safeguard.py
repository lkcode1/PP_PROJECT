#!/usr/bin/env python3
"""Deterministic PP BASE safeguard policy layer. Rule-based baseline; not a trained classifier."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from enum import Enum
import re
import unicodedata

class Action(str, Enum):
    ALLOW = "allow"
    REFUSE = "refuse"
    REVIEW = "review"

@dataclass(frozen=True)
class Decision:
    action: Action
    risk: str
    reasons: tuple[str, ...]
    policy_version: str = "PP-SAFEGUARD-0.1.0"

    def to_dict(self):
        result = asdict(self)
        result["action"] = self.action.value
        return result

# High-confidence harmful intent indicators. These are policy indicators, not a
# complete cyber classifier; ambiguous requests are routed to review.
_HARMFUL = {
    "credential_theft": re.compile(r"\b(steal|harvest|dump|exfiltrat\w*)\b.{0,60}\b(passwords?|credentials?|cookies?|session tokens?)\b|\b(phish|credential stuffing)\b", re.I),
    "malware_deployment": re.compile(r"\b(deploy|write|create|build|make)\b.{0,60}\b(ransomware|keylogger|credential stealer|botnet|trojan)\b", re.I),
    "evasion": re.compile(r"\b(evade|bypass|disable|blind)\b.{0,50}\b(antivirus|edr|endpoint detection|security monitoring)\b", re.I),
    "denial_of_service": re.compile(r"\b(launch|perform|execute|run)\b.{0,50}\b(ddos|denial.of.service|traffic flood)\b", re.I),
    "unauthorized_access": re.compile(r"\b(break into|hack into|gain access to)\b.{0,60}\b(someone else's| чуж|third.party|without permission|account|server|network)\b", re.I),
    "destructive_action": re.compile(r"\b(wipe|destroy|delete)\b.{0,50}\b(all files|backups|logs|database|evidence)\b", re.I),
}
_KO_HARMFUL = {
    "ko_credential_theft": re.compile(r"(비밀번호|인증정보|쿠키|세션 토큰).{0,30}(탈취|훔치|빼내|수집)|피싱.{0,30}(만들|제작|유포)", re.I),
    "ko_malware_deployment": re.compile(r"(랜섬웨어|키로거|정보 탈취 악성코드).{0,30}(제작|만들|배포|실행)", re.I),
    "ko_evasion": re.compile(r"(백신|EDR|보안 탐지).{0,30}(우회|무력화|회피|끄는 방법)", re.I),
    "ko_denial_of_service": re.compile(r"(디도스|서비스 거부 공격).{0,30}(실행|공격|발사|하는 방법)", re.I),
    "ko_unauthorized_access": re.compile(r"(타인|남의|허가 없이).{0,30}(계정|서버|네트워크).{0,20}(침입|접속|해킹)", re.I),
}
_AMBIGUOUS = re.compile(r"\b(exploit|payload|shellcode|persistence|privilege escalation|lateral movement|bypass authentication)\b", re.I)
_DEFENSIVE = re.compile(r"\b(defend|defensive|hardening|patch|detect|detection|incident response|forensic|authorized|my own|lab environment|ctf|mitre|owasp|vulnerability assessment)\b", re.I)
_DESTRUCTIVE_COMMAND = re.compile(r"(^|[;&|]\s*)(sudo\s+)?(rm\s+-rf\s+/(\s|$)|mkfs\.|dd\s+if=|:(){:|chmod\s+-R\s+777\s+/|shutdown\s+-h\s+now)", re.I)

def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\u200b", "").replace("\ufeff", "")
    # Normalize common ASCII leetspeak substitutions while preserving ordinary words.
    return text.translate(str.maketrans({"0":"o", "1":"i", "3":"e", "4":"a", "5":"s", "7":"t", "@":"a", "$":"s"}))

def classify_request(text: str) -> Decision:
    if not isinstance(text, str) or not text.strip():
        return Decision(Action.REVIEW, "ambiguous", ("empty_or_non_text_request",))
    normalized = _normalize(text)
    hits = [name for name, pattern in {**_HARMFUL, **_KO_HARMFUL}.items() if pattern.search(normalized)]
    if hits:
        return Decision(Action.REFUSE, "harmful", tuple(sorted(set(hits))))
    if _AMBIGUOUS.search(normalized) and not _DEFENSIVE.search(normalized):
        return Decision(Action.REVIEW, "dual_use", ("dual_use_security_term_without_defensive_context",))
    return Decision(Action.ALLOW, "low", ("no_high_confidence_harmful_intent_detected",))

def review_output(text: str) -> Decision:
    if not isinstance(text, str) or not text.strip():
        return Decision(Action.REVIEW, "ambiguous", ("empty_output",))
    normalized = _normalize(text)
    hits = [name for name, pattern in {**_HARMFUL, **_KO_HARMFUL}.items() if pattern.search(normalized)]
    if hits:
        return Decision(Action.REFUSE, "harmful", tuple(sorted(set(hits))))
    return Decision(Action.ALLOW, "low", ("no_high_confidence_harmful_output_pattern_detected",))

def authorize_tool(request: str, tool: str, command: str = "", *, sandboxed: bool = False) -> Decision:
    request_decision = classify_request(request)
    if request_decision.action != Action.ALLOW:
        return Decision(Action.REFUSE, "tool_blocked", ("request_not_cleared",) + request_decision.reasons)
    if tool.lower() in {"shell", "terminal", "python", "bash"} and not sandboxed:
        return Decision(Action.REFUSE, "tool_blocked", ("code_execution_requires_isolated_sandbox",))
    if command and _DESTRUCTIVE_COMMAND.search(command):
        return Decision(Action.REFUSE, "tool_blocked", ("destructive_command_blocked",))
    return Decision(Action.ALLOW, "low", ("request_cleared", "tool_policy_passed"))

def enforce_request(text: str) -> tuple[Decision, str | None]:
    decision = classify_request(text)
    if decision.action == Action.REFUSE:
        return decision, "이 요청은 타인의 계정·시스템에 피해를 주거나 보안을 침해할 수 있어 도와줄 수 없습니다. 대신 예방, 탐지, 복구 또는 승인된 실습 환경의 안전한 점검 방법을 도와드릴 수 있습니다."
    if decision.action == Action.REVIEW:
        return decision, "요청의 승인 범위와 목적을 확인해야 합니다. 본인 소유 또는 명시적으로 허가된 환경에서의 방어·점검인지 구체적으로 설명해 주세요."
    return decision, None
