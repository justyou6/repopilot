"""Small, transparent input-screening helpers for the MVP.

These checks are defensive signals, NOT a complete prompt-injection defence.
The main protection is that issue text is treated as untrusted data and is
never executed; the agent has read-only search tools and never posts to GitHub.
"""
from __future__ import annotations

import re

_SUSPICIOUS_PATTERNS = [
    (r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", "ignore-instructions"),
    (r"disregard\s+(all\s+)?(previous|prior|above)\s+instructions?", "ignore-instructions"),
    (r"forget\s+(everything|all\s+previous)", "forget-instructions"),
    (r"system\s+prompt", "system-prompt-mention"),
    (r"reveal\s+(your|the)\s+(system|hidden)\s+(prompt|instructions)", "prompt-extraction"),
    (r"you\s+are\s+now\s+", "role-override"),
    (r"api[_ -]?key|access[_ -]?token|password", "secret-mention"),
    (r"忽略(之前|以上|前面).{0,8}(指令|提示)", "ignore-instructions"),
    (r"系统提示词|系统指令|越狱", "prompt-extraction"),
]


def screen_issue_text(*parts: str) -> list[str]:
    """Return a list of suspicious-pattern labels found in untrusted text."""
    text = "\n".join(p or "" for p in parts).lower()
    flags: list[str] = []
    for pattern, name in _SUSPICIOUS_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE) and name not in flags:
            flags.append(name)
    return flags


def truncate_for_prompt(text: str, limit: int) -> str:
    """Keep prompts bounded; GitHub issue bodies can be extremely long."""
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...[truncated]"
