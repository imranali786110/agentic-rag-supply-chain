"""
governance.py
-------------
Enterprise AI guardrails layer.

Maps directly to the JD requirement: "Collaborate with security and
governance teams to ensure solutions are secure and compliant, embedding
PDPA and enterprise policy requirements into your designs."

This module is intentionally small and dependency-free so it's easy to
audit — governance code should be the most readable code in the repo,
not the cleverest.

Includes:
  - PII / PDPA-sensitive pattern redaction (NRIC, phone, email, credit card)
  - A lightweight prompt-injection heuristic scanner
  - An append-only JSONL audit logger (auditability + monitoring of AI
    interactions, as called out in the JD)
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List


# --- PDPA / PII redaction -----------------------------------------------

_PATTERNS = {
    # Singapore NRIC/FIN format: 1 letter, 7 digits, 1 letter
    "nric": re.compile(r"\b[STFG]\d{7}[A-Z]\b", re.IGNORECASE),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone_sg": re.compile(r"\b(?:\+65[-\s]?)?[689]\d{3}[-\s]?\d{4}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
}


def redact_pii(text: str) -> tuple[str, List[str]]:
    """Redacts likely PDPA-sensitive data. Returns (redacted_text, categories_found)."""
    found = []
    redacted = text
    for label, pattern in _PATTERNS.items():
        if pattern.search(redacted):
            found.append(label)
            redacted = pattern.sub(f"[REDACTED:{label.upper()}]", redacted)
    return redacted, found


# --- Prompt injection heuristics -----------------------------------------

_INJECTION_MARKERS = [
    r"ignore (?:all |any |previous |the )*instructions",
    r"disregard (your|all) (system|previous) prompt",
    r"you are now",
    r"act as (an? )?(unrestricted|jailbroken|dan)",
    r"reveal (your|the) (system prompt|instructions)",
    r"</?(system|assistant|user)>",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_MARKERS]


def scan_for_prompt_injection(text: str) -> dict:
    """Heuristic scanner — flags suspicious content for human review.
    This is NOT a substitute for a proper enterprise guardrail service;
    it's a first-pass filter to show the design pattern."""
    hits = [p.pattern for p in _INJECTION_RE if p.search(text)]
    return {
        "flagged": len(hits) > 0,
        "matched_patterns": hits,
        "risk_level": "high" if len(hits) >= 2 else ("medium" if hits else "low"),
    }


# --- Audit logging ---------------------------------------------------------

@dataclass
class AuditEvent:
    timestamp: float
    actor: str
    action: str
    detail: dict


class AuditLogger:
    """Append-only JSONL audit trail for AI interactions.
    In production this would ship to a SIEM / enterprise log pipeline;
    here it demonstrates the pattern with a local file sink."""

    def __init__(self, path: str = "audit_log.jsonl"):
        self.path = Path(path)

    def log(self, actor: str, action: str, detail: dict) -> None:
        event = AuditEvent(time.time(), actor, action, detail)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event.__dict__, default=str) + "\n")

    def read_all(self) -> List[dict]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


def apply_guardrails(user_input: str, logger: AuditLogger, actor: str = "user") -> dict:
    """Single entry point the agent calls before processing any input."""
    redacted_text, pii_found = redact_pii(user_input)
    injection_check = scan_for_prompt_injection(user_input)

    logger.log(
        actor=actor,
        action="guardrail_check",
        detail={
            "pii_found": pii_found,
            "injection_flagged": injection_check["flagged"],
            "risk_level": injection_check["risk_level"],
        },
    )

    return {
        "safe_text": redacted_text,
        "pii_found": pii_found,
        "injection_check": injection_check,
        "blocked": injection_check["risk_level"] == "high",
    }
