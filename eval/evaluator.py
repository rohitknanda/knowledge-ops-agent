"""
Evaluator & Observability
-------------------------
Saves a structured JSON log for every query —
traces, scores, and failures are all recorded.
"""

import json
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


def log_evaluation(state: dict) -> dict:
    """Saves a structured log entry for the query result."""
    log_file = os.getenv("LOG_FILE", "./eval/logs.json")

    scores = state.get("retrieval_scores", [])
    avg_score = round(sum(scores) / len(scores), 3) if scores else 0.0

    entry = {
        "timestamp": datetime.now().isoformat(),
        "session_id": state.get("session_id", "default"),
        "query": state.get("query", ""),
        "plan": state.get("plan", {}),
        "docs_retrieved": len(state.get("retrieved_docs", [])),
        "retrieval_scores": scores,
        "avg_retrieval_score": avg_score,
        "grounding_score": state.get("grounding_score", 0.0),
        "flagged": state.get("flagged", False),
        "agent_trace": state.get("trace", []),
        "final_answer_preview": state.get("final_answer", "")[:300],
        "sources_used": list({
            d["source"]
            for d in state.get("retrieved_docs", [])
        }),
    }

    # Load existing logs
    logs = []
    if os.path.exists(log_file):
        try:
            with open(log_file, "r") as f:
                logs = json.load(f)
        except json.JSONDecodeError:
            logs = []

    logs.append(entry)

    # Ensure directory exists (only if log_file has a directory component)
    log_dir = os.path.dirname(log_file)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    with open(log_file, "w") as f:
        json.dump(logs, f, indent=2)

    _print_summary(entry)
    return entry


def _print_summary(entry: dict) -> None:
    """Prints a summary of the evaluation to the console."""
    print("\n" + "=" * 50)
    print("  EVALUATION SUMMARY")
    print("=" * 50)
    print(f"  Query       : {entry['query'][:60]}...")
    print(f"  Docs Found  : {entry['docs_retrieved']}")
    print(f"  Avg Score   : {entry['avg_retrieval_score']}")
    print(f"  Grounding   : {entry['grounding_score']}")
    print(f"  Flagged     : {entry['flagged']}")
    print(f"  Sources     : {entry['sources_used']}")
    print(f"  Agent Trace :")
    for step in entry["agent_trace"]:
        print(f"    -> {step}")
    print("=" * 50 + "\n")


def get_all_logs() -> list:
    """Returns all stored log entries."""
    log_file = os.getenv("LOG_FILE", "./eval/logs.json")
    if not os.path.exists(log_file):
        return []
    with open(log_file, "r") as f:
        return json.load(f)
