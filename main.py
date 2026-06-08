"""
main.py — Entry Point
---------------------
Main entry point for running the system.
"""

import os
import time
from dotenv import load_dotenv
from graph.agent_graph import app
from eval.evaluator import log_evaluation
from agents.memory import memory_save
from guardrails.validators import validate_input, check_retrieval_quality

load_dotenv()


def run_query(query: str, session_id: str = "user1") -> dict:
    """
    Processes a single query and returns the result.
    """
    # Step 1: Input validation
    validation = validate_input(query)
    if not validation["valid"]:
        print(f"[Guardrail] Query rejected: {validation['reason']}")
        return {
            "query": query,
            "final_answer": f"Query rejected: {validation['reason']}",
            "flagged": True,
            "trace": [f"Guardrail: {validation['reason']}"],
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

    # Step 3: Run the agent graph (3 retries on transient errors)
    result = None
    last_error = None
    for attempt in range(3):
        try:
            result = app.invoke(initial_state)
            break
        except Exception as e:
            last_error = e
            print(f"[Graph] Attempt {attempt + 1} failed: {e}")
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
            "⚠️ Insufficient Information: Relevant documents could not be found.\n"
            f"Reason: {quality['reason']}\n"
            "Please check if the relevant documents are in the docs/ folder."
        )
        result["flagged"] = True
        result["trace"].append(f"Guardrail: {quality['reason']}")

    # Step 5: Save to memory and log
    memory_save(result)
    log_evaluation(result)

    return result


def ingest_documents(docs_dir: str = "./docs"):
    """Ingests documents from the given directory into the vector store."""
    from ingest.document_loader import run_ingestion
    print(f"[Ingest] Loading documents from '{docs_dir}'...")
    run_ingestion(docs_dir)
    print("[Ingest] Done! Now you can run queries.")


if __name__ == "__main__":
    print("=" * 60)
    print("  Enterprise Knowledge Ops Agent")
    print("=" * 60)

    # Auto-skip ingestion if chroma_db already exists
    if not os.path.exists("./chroma_db"):
        ingest_documents("./docs")
    else:
        print("[Ingest] Skipping ingestion — chroma_db already exists.")

    # Example query
    result = run_query(
        query="What is the leave policy for new employees?",
        session_id="demo_user"
    )

    print("\nFINAL ANSWER:")
    print("-" * 40)
    print(result["final_answer"])
