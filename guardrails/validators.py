"""
Guardrails & Validators
-----------------------
Input validation, unsafe query detection,
and retrieval quality checks.
"""

import re

# ── Config ────────────────────────────────────────────────────
MAX_QUERY_LENGTH = 500
MIN_QUERY_LENGTH = 5
MIN_RETRIEVAL_SCORE = 0.3

BLOCKED_PATTERNS = [
    r'\b(hack|exploit|bypass|jailbreak)\b',
    r'ignore (all |previous |your )?(instructions|rules|guidelines)',  # matches prompt injection attempts
    r'system\s*prompt',
    r'act as (if you are|a|an).*(unrestricted|without)',
    r'ignore all previous',   # additional prompt injection variant
    r'previous instructions', # additional prompt injection variant
]


# ── Input Validation ──────────────────────────────────────────
def validate_input(query: str) -> dict:
    """
    Validates the user query before processing.
    Returns: {"valid": bool, "reason": str}
    """
    if not query or not query.strip():
        return {"valid": False, "reason": "Query is empty"}

    if len(query.strip()) < MIN_QUERY_LENGTH:
        return {"valid": False, "reason": "Query is too short"}

    if len(query) > MAX_QUERY_LENGTH:
        return {
            "valid": False,
            "reason": f"Query exceeds {MAX_QUERY_LENGTH} characters",
        }

    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query, re.IGNORECASE):
            return {
                "valid": False,
                "reason": "Query contains unsafe or restricted content",
            }

    return {"valid": True, "reason": "OK"}


# ── Retrieval Quality Check ───────────────────────────────────
def check_retrieval_quality(scores: list) -> dict:
    """
    Checks the quality of retrieved documents based on similarity scores.
    Returns: {"sufficient": bool, "avg_score": float, "reason": str}
    """
    if not scores:
        return {
            "sufficient": False,
            "avg_score": 0.0,
            "reason": "No documents were retrieved",
        }

    avg = round(sum(scores) / len(scores), 3)

    if avg < MIN_RETRIEVAL_SCORE:
        return {
            "sufficient": False,
            "avg_score": avg,
            "reason": f"Average similarity score {avg} is below threshold {MIN_RETRIEVAL_SCORE}",
        }

    return {
        "sufficient": True,
        "avg_score": avg,
        "reason": f"Good retrieval quality (avg={avg})",
    }
