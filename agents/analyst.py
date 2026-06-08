"""
Analyst Agent
-------------
Expert thinker — performs cross-document reasoning
over retrieved documents to generate an answer.
Uses Google Gemini API.
"""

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


def analyst_agent(state: dict) -> dict:
    if not state.get("retrieved_docs"):
        state["draft_answer"] = (
            "No relevant documents were found to answer this query."
        )
        state["trace"].append("Analyst: No docs available — skipped")
        return state

    llm = get_llm()

    context_parts = []
    for i, doc in enumerate(state["retrieved_docs"], 1):
        context_parts.append(
            f"[Document {i} | Source: {doc['source']} | "
            f"Page: {doc['page']} | Score: {doc['score']}]\n"
            f"{doc['content']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    prompt = f"""
You are an expert analyst for enterprise knowledge management.

Answer the user query using ONLY the provided source documents.
For every claim, cite the source like: [Source: filename, Page: X]
If documents don't have enough info, say so clearly.
Be precise, factual, and professional.

User Query: {state['query']}

Source Documents:
{context}

Provide a comprehensive answer with clear source citations.
"""

    response = _invoke_llm(llm, prompt)
    state["draft_answer"] = response.content
    state["trace"].append("Analyst: Draft answer created with source citations")
    return state
