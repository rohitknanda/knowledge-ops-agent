"""
Guardrails and validators
-------------------------
Input validation, unsafe query detection, and retrieval quality checks.
"""

import re

MAX_QUERY_LENGTH = 500
MIN_QUERY_LENGTH = 5
MIN_RETRIEVAL_SCORE = 0.3

BLOCKED_PATTERNS = [
    r"\b(hack|exploit|bypass|jailbreak)\b",
    r"ignore (all |previous |your )?(instructions|rules|guidelines)",
    r"system\s*prompt",
    r"act as (if you are|a|an).*(unrestricted|without)",
    r"ignore all previous",
    r"previous instructions",
]


def validate_input(query: str) -> dict:
    """Validate the user query before processing."""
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


def check_retrieval_quality(scores: list) -> dict:
    """Check retrieved document quality based on similarity scores."""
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
