"""
Memory Agent
------------
Note-keeper — stores conversation history so the
system can remember previous context across turns.
"""

# In-memory session store (use Redis in production)
_memory_store: dict = {}


def memory_agent(state: dict) -> dict:
    session_id = state.get("session_id", "default")

    # Load existing history for this session
    if session_id not in _memory_store:
        _memory_store[session_id] = []

    history = _memory_store[session_id]
    state["conversation_history"] = history.copy()

    state["trace"].append(
        f"Memory: Session '{session_id}' — "
        f"{len(history)} prior turn(s) loaded"
    )
    return state


def memory_save(state: dict) -> None:
    """Call this after final answer to save the turn."""
    session_id = state.get("session_id", "default")
    if session_id not in _memory_store:
        _memory_store[session_id] = []

    _memory_store[session_id].append({
        "query": state.get("query", ""),
        "answer": state.get("final_answer", ""),
    })

    # Keep only last 10 turns per session
    _memory_store[session_id] = _memory_store[session_id][-10:]


def memory_clear(session_id: str = "default") -> None:
    """Clears the conversation history for the given session."""
    if session_id in _memory_store:
        del _memory_store[session_id]
