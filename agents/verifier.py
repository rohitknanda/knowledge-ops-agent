"""
Verifier Agent
--------------
Compares the answer against source documents to detect hallucinations.
Uses Google Gemini API.
"""

import json
import logging
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

load_dotenv()

MIN_GROUNDING_SCORE = float(os.getenv("MIN_GROUNDING_SCORE", 0.6))


def get_llm():
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0,
        timeout=30,
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def _invoke_llm(llm, prompt: str):
    return llm.invoke(prompt)


def parse_json_safe(text: str) -> dict:
    try:
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError("No JSON object found in response")
        return json.loads(text[start:end])
    except Exception as exc:
        logger.warning(
            "Verifier: failed to parse LLM JSON response (%s); defaulting score to 0.5",
            exc,
        )
        return {"score": 0.5, "grounded": True, "reason": "Parse error"}


def verifier_agent(state: dict) -> dict:
    if not state.get("draft_answer"):
        state["final_answer"] = "Unable to generate an answer."
        state["grounding_score"] = 0.0
        state["flagged"] = True
        state["trace"].append("Verifier: No draft answer to verify")
        return state

    if not state.get("retrieved_docs"):
        state["final_answer"] = (
            "Low Confidence: No source documents retrieved. "
            "Please consult original documents directly."
        )
        state["grounding_score"] = 0.0
        state["flagged"] = True
        state["trace"].append("Verifier: FLAGGED - no source docs")
        return state

    llm = get_llm()
    sources_text = "\n\n".join([
        doc["content"] for doc in state["retrieved_docs"]
    ])

    prompt = f"""
You are a grounding verification agent.
Check if the Answer is supported by the Source Documents.

Answer to verify:
{state['draft_answer']}

Source Documents:
{sources_text}

Rate grounding from 0.0 to 1.0.
Return ONLY this JSON, no other text:
{{
  "score": 0.85,
  "grounded": true,
  "reason": "brief explanation",
  "unsupported_claims": []
}}
"""

    response = _invoke_llm(llm, prompt)
    result = parse_json_safe(response.content)
    score = float(result.get("score", 0.5))
    state["grounding_score"] = round(score, 3)

    if score < MIN_GROUNDING_SCORE:
        state["final_answer"] = (
            f"Low Confidence Answer (score: {score:.2f})\n\n"
            f"Reason: {result.get('reason', 'Unknown')}\n\n"
            "Please consult original documents directly."
        )
        state["flagged"] = True
        state["trace"].append(
            f"Verifier: FLAGGED - score={score:.2f} below {MIN_GROUNDING_SCORE}"
        )
    else:
        state["final_answer"] = state["draft_answer"]
        state["flagged"] = False
        state["trace"].append(f"Verifier: PASSED - score={score:.2f}")

    return state
