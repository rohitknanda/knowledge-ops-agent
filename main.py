"""
main.py - single-query entry point
----------------------------------
Runs one demo query through the Enterprise Knowledge Ops Agent.
"""

import os
import time

from dotenv import load_dotenv

from agents.memory import memory_save
from eval.evaluator import log_evaluation
from graph.agent_graph import app
from guardrails.validators import check_retrieval_quality, validate_input

load_dotenv()


def run_query(query: str, session_id: str = "user1") -> dict:
    """Process a single query and return the full agent state."""
    validation = validate_input(query)
    if not validation["valid"]:
        print(f"[Guardrail] Query rejected: {validation['reason']}")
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
            print(f"[Graph] Attempt {attempt + 1} failed: {exc}")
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
            "Please check if the relevant documents are in the docs/ folder."
        )
        result["flagged"] = True
        result["trace"].append(f"Guardrail: {quality['reason']}")

    memory_save(result)
    log_evaluation(result)
    return result


def ingest_documents(docs_dir: str = "./docs"):
    """Ingest documents from the given directory into the vector store."""
    from ingest.document_loader import run_ingestion

    print(f"[Ingest] Loading documents from '{docs_dir}'...")
    run_ingestion(docs_dir)
    print("[Ingest] Done. You can now run queries.")


if __name__ == "__main__":
    print("=" * 60)
    print("  Enterprise Knowledge Ops Agent")
    print("=" * 60)

    if not os.path.exists("./chroma_db"):
        ingest_documents("./docs")
    else:
        print("[Ingest] Skipping ingestion - chroma_db already exists.")

    result = run_query(
        query="What is the leave policy for new employees?",
        session_id="demo_user",
    )

    print("\nFINAL ANSWER:")
    print("-" * 40)
    print(result["final_answer"])
