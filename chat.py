"""
chat.py - interactive terminal chat interface
---------------------------------------------
Conversational CLI for the Enterprise Knowledge Ops Agent.
"""

import os
import time

from dotenv import load_dotenv

from agents.memory import memory_clear, memory_save
from eval.evaluator import log_evaluation
from graph.agent_graph import app
from guardrails.validators import check_retrieval_quality, validate_input

load_dotenv()

SESSION_ID = "chat_user"


def ensure_vectorstore():
    """Create the vector store on first run if it does not exist."""
    if not os.path.exists("./chroma_db"):
        print("[Ingest] chroma_db not found - ingesting documents...")
        from ingest.document_loader import run_ingestion

        run_ingestion("./docs")
        print("[Ingest] Done. Vector store is ready.\n")
    else:
        print("[Ingest] Vector store already exists. Skipping ingestion.\n")


def run_query(query: str, session_id: str = SESSION_ID) -> dict:
    """Validate input, run the graph, check quality, save memory, and log."""
    validation = validate_input(query)
    if not validation["valid"]:
        return {
            "query": query,
            "session_id": session_id,
            "final_answer": f"Query rejected: {validation['reason']}",
            "flagged": True,
            "trace": [f"Guardrail: {validation['reason']}"],
            "retrieved_docs": [],
            "retrieval_scores": [],
            "grounding_score": 0.0,
            "plan": {},
        }

    initial_state = {
        "query": query,
        "session_id": session_id,
        "plan": {},
        "retrieved_docs": [],
        "retrieval_scores": [],
        "draft_answer": "",
        "final_answer": "",
        "grounding_score": 0.0,
        "flagged": False,
        "trace": [],
        "conversation_history": [],
    }

    result = None
    last_error = None
    for attempt in range(3):
        try:
            result = app.invoke(initial_state)
            break
        except Exception as exc:
            last_error = exc
            print(f"  [Graph] Attempt {attempt + 1} failed: {exc}")
            if attempt < 2:
                time.sleep(2)

    if result is None:
        result = dict(initial_state)
        result["final_answer"] = f"System error after 3 attempts: {last_error}"
        result["flagged"] = True
        result["trace"].append(f"Graph ERROR: {last_error}")

    quality = check_retrieval_quality(result.get("retrieval_scores", []))
    if not quality["sufficient"] and not result.get("flagged"):
        result["final_answer"] = (
            "Insufficient Information: Relevant documents could not be found.\n"
            f"Reason: {quality['reason']}\n"
            "Please check that the relevant documents are in the docs/ folder."
        )
        result["flagged"] = True
        result["trace"].append(f"Guardrail: {quality['reason']}")

    memory_save(result)
    log_evaluation(result)
    return result


def print_banner():
    print("=" * 60)
    print("   Enterprise Knowledge Ops Agent - Chat Interface")
    print("=" * 60)
    print("  Commands:")
    print("    trace  - show the agent trace for the last answer")
    print("    clear  - clear conversation history for this session")
    print("    quit   - exit the chat")
    print("=" * 60)
    print()


def print_result_summary(result: dict):
    scores = result.get("retrieval_scores", [])
    avg = round(sum(scores) / len(scores), 3) if scores else 0.0
    sources = sorted({doc["source"] for doc in result.get("retrieved_docs", [])})

    print()
    print(f"  Docs Found  : {len(result.get('retrieved_docs', []))}")
    print(f"  Avg Score   : {avg}")
    print(f"  Grounding   : {result.get('grounding_score', 0.0)}")
    print(f"  Flagged     : {result.get('flagged', False)}")
    print(f"  Sources     : {sources if sources else 'none'}")
    print()


def main():
    ensure_vectorstore()
    print_banner()

    last_result = None
    turn = 1

    while True:
        try:
            user_input = input(f"You [{turn}]: ").strip()
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "clear":
            memory_clear(SESSION_ID)
            last_result = None
            turn = 1
            print("[Memory] Conversation history cleared.\n")
            continue

        if user_input.lower() == "trace":
            if last_result is None:
                print("[Trace] No query has been run yet.\n")
            else:
                print("\n[Agent Trace]")
                for step in last_result.get("trace", []):
                    print(f"  -> {step}")
                print()
            continue

        print()
        result = run_query(user_input, session_id=SESSION_ID)
        last_result = result

        print(f"Agent: {result['final_answer']}")
        print_result_summary(result)
        turn += 1


if __name__ == "__main__":
    main()
