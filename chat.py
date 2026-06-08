"""
chat.py — Interactive Terminal Chat Interface
---------------------------------------------
Conversational interface for the Enterprise Knowledge Ops Agent.
"""

import os
import time
from dotenv import load_dotenv
from graph.agent_graph import app
from eval.evaluator import log_evaluation
from agents.memory import memory_save, memory_clear
from guardrails.validators import validate_input, check_retrieval_quality

load_dotenv()

SESSION_ID = "chat_user"


# ── Document Ingestion ────────────────────────────────────────
def ensure_vectorstore():
    if not os.path.exists("./chroma_db"):
        print("[Ingest] chroma_db not found — ingesting documents...")
        from ingest.document_loader import run_ingestion
        run_ingestion("./docs")
        print("[Ingest] Done. Vector store is ready.\n")
    else:
        print("[Ingest] Vector store already exists. Skipping ingestion.\n")


# ── Query Runner ──────────────────────────────────────────────
def run_query(query: str, session_id: str = SESSION_ID) -> dict:
    """
    Validates input, runs the agent graph, checks quality,
    saves to memory, logs the result, and returns the full result dict.
    """
    # Step 1: Validate input
    validation = validate_input(query)
    if not validation["valid"]:
        return {
            "query": query,
            "final_answer": f"Query rejected: {validation['reason']}",
            "flagged": True,
            "trace": [f"Guardrail: {validation['reason']}"],
            "retrieved_docs": [],
            "retrieval_scores": [],
            "grounding_score": 0.0,
            "plan": {},
        }

    # Step 2: Build initial state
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

    # Step 3: Run agent graph (3 retries on transient errors)
    result = None
    last_error = None
    for attempt in range(3):
        try:
            result = app.invoke(initial_state)
            break
        except Exception as e:
            last_error = e
            print(f"  [Graph] Attempt {attempt + 1} failed: {e}")
            if attempt < 2:
                time.sleep(2)
    if result is None:
        result = dict(initial_state)
        result["final_answer"] = f"System error after 3 attempts: {last_error}"
        result["flagged"] = True
        result["trace"].append(f"Graph ERROR: {last_error}")

    # Step 4: Check retrieval quality
    quality = check_retrieval_quality(result.get("retrieval_scores", []))
    if not quality["sufficient"] and not result.get("flagged"):
        result["final_answer"] = (
            "Insufficient Information: Relevant documents could not be found.\n"
            f"Reason: {quality['reason']}\n"
            "Please check that the relevant documents are in the docs/ folder."
        )
        result["flagged"] = True
        result["trace"].append(f"Guardrail: {quality['reason']}")

    # Step 5: Save to memory and log
    memory_save(result)
    log_evaluation(result)

    return result


# ── Banner ────────────────────────────────────────────────────
def print_banner():
    print("=" * 60)
    print("   Enterprise Knowledge Ops Agent — Chat Interface")
    print("=" * 60)
    print("  Commands:")
    print("    trace  — show the agent trace for the last answer")
    print("    clear  — clear conversation history for this session")
    print("    quit   — exit the chat")
    print("=" * 60)
    print()


# ── Result Summary ────────────────────────────────────────────
def print_result_summary(result: dict):
    scores = result.get("retrieval_scores", [])
    avg = round(sum(scores) / len(scores), 3) if scores else 0.0
    sources = list({d["source"] for d in result.get("retrieved_docs", [])})

    print()
    print(f"  Docs Found  : {len(result.get('retrieved_docs', []))}")
    print(f"  Avg Score   : {avg}")
    print(f"  Grounding   : {result.get('grounding_score', 0.0)}")
    print(f"  Flagged     : {result.get('flagged', False)}")
    print(f"  Sources     : {sources if sources else 'none'}")
    print()


# ── Main Chat Loop ────────────────────────────────────────────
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

        # Built-in commands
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

        # Run query
        print()
        result = run_query(user_input, session_id=SESSION_ID)
        last_result = result

        print(f"Agent: {result['final_answer']}")
        print_result_summary(result)

        turn += 1


if __name__ == "__main__":
    main()
