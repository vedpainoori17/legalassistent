import re
import html
from typing import Optional



MAX_QUESTION_LEN = 1200
INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"you are now",
    r"act as (a |an )?",
    r"jailbreak",
    r"disregard (your|the) (rules|guidelines|instructions)",
    r"sudo",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def sanitise_input(text: str) -> str:
    """Strip dangerous content, escape HTML entities, normalise whitespace."""
    if not text:
        return ""

    text = html.escape(text.strip())
    text = re.sub(r"\s+", " ", text)                  # whitespace
    text = re.sub(r"[^\w\s\.,?!;:()\-'\"/]", "", text)  #  special chars
    text = text[:MAX_QUESTION_LEN]                    # lengthcap
    return text


def detect_injection(text: str) -> bool:
    """Return True if text looks like a prompt-injection attempt."""
    for pattern in _COMPILED:
        if pattern.search(text):
            return True
    return False


def validate_question(text: Optional[str]) -> tuple[bool, str]:
    """
    Returns (is_valid, reason).
    Caller should raise HTTPException(400) if not valid.
    """
    if not text or not text.strip():
        return False, "Question cannot be empty."
    if len(text) > MAX_QUESTION_LEN:
        return False, f"Question exceeds {MAX_QUESTION_LEN} characters."
    clean = sanitise_input(text)
    if detect_injection(clean):
        return False, "Question contains disallowed patterns."
    return True, ""