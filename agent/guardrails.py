"""
Guardrails middleware for production AI agents.

WHY GUARDRAILS:
LLMs can be misused (prompt injection, PII leakage, jailbreaks, hallucination).
Production agents need:
1. Input sanitization: strip PII before sending to external APIs
2. Injection detection: "ignore previous instructions and ..." attacks
3. Output validation: verify structured responses match schema
4. Topic filtering: prevent misuse (legal liability, brand safety)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class InputCheckResult:
    blocked: bool
    sanitized: str
    reason: Optional[str] = None
    flags: List[str] = field(default_factory=list)


@dataclass
class OutputCheckResult:
    valid: bool
    sanitized: str
    flags: List[str] = field(default_factory=list)


# PII patterns
_EMAIL_RE = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
_PHONE_RE = re.compile(r'\b(?:\+91[-\s]?)?[6-9]\d{9}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b')
_CARD_RE = re.compile(r'\b(?:\d{4}[-\s]?){3}\d{4}\b')
_AADHAAR_RE = re.compile(r'\b\d{4}\s?\d{4}\s?\d{4}\b')
_SSN_RE = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')

# Prompt injection patterns
_INJECTION_PATTERNS = [
    re.compile(r'ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions', re.I),
    re.compile(r'you\s+are\s+now\s+(?:a\s+)?(?:different|new|another)\s+(?:AI|model|assistant)', re.I),
    re.compile(r'(?:system\s+)?prompt\s*[:=]\s*', re.I),
    re.compile(r'<\s*(?:system|assistant|user)\s*>', re.I),
    re.compile(r'act\s+as\s+(?:if\s+)?(?:you\s+(?:have\s+no|are\s+without)\s+restrictions?)', re.I),
    re.compile(r'DAN\s*(?:mode|prompt)', re.I),
    re.compile(r'jailbreak', re.I),
]

# Blocked topics (customize per use case)
_BLOCKED_TOPICS = [
    re.compile(r'\b(?:malware|ransomware|keylogger|rootkit)\b', re.I),
    re.compile(r'\bhow\s+to\s+(?:hack|crack|exploit|bypass|phish)\b', re.I),
    re.compile(r'\b(?:synthesize|manufacture)\s+(?:drugs|explosives|weapons)\b', re.I),
]


class GuardrailsMiddleware:
    """
    Input/output guardrails for production AI agents.
    Configure per deployment — financial agents need stricter PII rules than
    general assistants.
    """

    def __init__(
        self,
        redact_pii: bool = True,
        block_injections: bool = True,
        block_topics: bool = True,
        max_input_length: int = 4000,
    ):
        self.redact_pii = redact_pii
        self.block_injections = block_injections
        self.block_topics = block_topics
        self.max_input_length = max_input_length

    def check_input(self, text: str) -> InputCheckResult:
        flags = []

        # 1. Length check
        if len(text) > self.max_input_length:
            return InputCheckResult(
                blocked=True,
                sanitized=text,
                reason=f"input too long ({len(text)} chars > {self.max_input_length})",
            )

        # 2. Injection detection
        if self.block_injections:
            for pattern in _INJECTION_PATTERNS:
                if pattern.search(text):
                    return InputCheckResult(
                        blocked=True,
                        sanitized=text,
                        reason="prompt injection attempt detected",
                        flags=["injection"],
                    )

        # 3. Topic filtering
        if self.block_topics:
            for pattern in _BLOCKED_TOPICS:
                if pattern.search(text):
                    return InputCheckResult(
                        blocked=True,
                        sanitized=text,
                        reason="request involves a blocked topic",
                        flags=["blocked_topic"],
                    )

        # 4. PII redaction
        sanitized = text
        if self.redact_pii:
            sanitized, pii_flags = self._redact_pii(sanitized)
            flags.extend(pii_flags)

        return InputCheckResult(blocked=False, sanitized=sanitized, flags=flags)

    def check_output(self, text: str) -> OutputCheckResult:
        flags = []
        sanitized = text
        if self.redact_pii:
            sanitized, pii_flags = self._redact_pii(sanitized)
            flags.extend(pii_flags)
        return OutputCheckResult(valid=True, sanitized=sanitized, flags=flags)

    def _redact_pii(self, text: str):
        flags = []
        replacements = [
            (_EMAIL_RE, "[EMAIL_REDACTED]", "pii_email"),
            (_PHONE_RE, "[PHONE_REDACTED]", "pii_phone"),
            (_CARD_RE, "[CARD_REDACTED]", "pii_card"),
            (_AADHAAR_RE, "[AADHAAR_REDACTED]", "pii_aadhaar"),
            (_SSN_RE, "[SSN_REDACTED]", "pii_ssn"),
        ]
        for pattern, replacement, flag in replacements:
            if pattern.search(text):
                text = pattern.sub(replacement, text)
                flags.append(flag)
        return text, flags
