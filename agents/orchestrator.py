"""
Orchestrator Agent
------------------
Converts the user query into a step-by-step execution plan.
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
            "Orchestrator: failed to parse LLM JSON response (%s); using default plan",
            exc,
        )
        return {
            "steps": ["retrieve", "analyse", "verify"],
            "needs_memory": False,
            "doc_focus": ["all"],
        }


def orchestrator_agent(state: dict) -> dict:
    llm = get_llm()

    history_text = ""
    if state.get("conversation_history"):
        history_text = "\n".join([
            f"Q: {item['query']}\nA: {item['answer']}"
            for item in state["conversation_history"][-3:]
        ])

    prompt = f"""
You are a planning agent for an enterprise knowledge system.

Previous conversation (if any):
{history_text or "None"}

User Query: {state['query']}

Create a JSON execution plan with these exact fields:
{{
  "steps": ["retrieve", "analyse", "verify"],
  "needs_memory": false,
  "doc_focus": ["HR policy", "SOP"],
  "reasoning": "brief reason"
}}

Return ONLY valid JSON, nothing else. No extra text.
"""

    response = _invoke_llm(llm, prompt)
    plan = parse_json_safe(response.content)

    state["plan"] = plan
    state["trace"].append(
        f"Orchestrator: Plan created - steps={plan.get('steps', [])}"
    )
    return state
