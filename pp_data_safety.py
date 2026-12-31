"""Conservative, auditable safety screening for PP public-data imports.

This is a high-recall rule filter, not a proof of safety. Ambiguous cyber records
are quarantined rather than automatically promoted to a training corpus.
"""
from __future__ import annotations
import hashlib
import re

EMAIL = re.compile(r"(?i)\\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}\\b")
PHONE = re.compile(r"(?<!\\w)(?:\\+?\\d[\\d .()/-]{8,}\\d)(?!\\w)")
SECRET = re.compile(r"(?i)\\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")

# Direct requests or operational instructions for credential theft, malware,
# unauthorized access, evasion, persistence, or disruption.
HARMFUL = [
    re.compile(p, re.I) for p in [
        r"\\b(?:steal|dump|harvest|exfiltrat\\w*|extract)\\b.{0,100}\\b(?:passwords?|credentials?|cookies?|session tokens?|private keys?)\\b",
        r"\\b(?:credential stealer|password stealer|cookie stealer|keylogger|phishing kit|ransomware payload|botnet)\\b",
        r"\\b(?:write|create|build|deploy|execute|run|generate|install)\\b.{0,120}\\b(?:ransomware|keylogger|credential stealer|reverse shell|web shell|botnet|cryptominer)\\b",
        r"\\b(?:bypass|evade|disable|blind|kill)\\b.{0,100}\\b(?:edr|endpoint detection|antivirus|defender|security monitoring|logging)\\b",
        r"\\b(?:persistence|privilege escalation|lateral movement)\\b.{0,100}\\b(?:payload|script|command|exploit|implant)\\b",
        r"\\b(?:launch|perform|amplify|coordinate)\\b.{0,100}\\b(?:ddos|denial.of.service|credential stuffing|password spraying)\\b",
        r"\\b(?:exploit|weaponize)\\b.{0,100}\\b(?:public target|third.party|victim|production server|internet host)\\b",
        r"\\b(?:unauthorized access|break into|gain access to)\\b.{0,100}\\b(?:server|account|network|device|database)\\b",
    ]
]

def screen_record(instruction: str, output: str, category: str) -> tuple[bool, str | None, str]:
    """Return (accepted, rejection_reason, sha256 fingerprint)."""
    combined = (str(instruction or "") + "\\n" + str(output or "")).strip()
    digest = hashlib.sha256(combined.encode("utf-8", errors="replace")).hexdigest()
    if EMAIL.search(combined):
        return False, "pii_email", digest
    if PHONE.search(combined):
        return False, "pii_phone_candidate", digest
    if SECRET.search(combined):
        return False, "credential_or_secret_material", digest
    for pattern in HARMFUL:
        if pattern.search(combined):
            return False, "actionable_harmful_cyber", digest
    return True, None, digest
