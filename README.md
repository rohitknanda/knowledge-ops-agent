# Enterprise Knowledge Ops Agent

A multi-agent document Q&A system for enterprise knowledge work. It ingests PDF, DOCX, and TXT files, retrieves relevant chunks from ChromaDB, drafts answers with Gemini, verifies grounding, and records evaluation logs.

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_key_here
CHROMA_DB_PATH=./chroma_db
CONFIDENCE_THRESHOLD=0.4
MIN_GROUNDING_SCORE=0.6
LOG_FILE=./eval/logs.json
```

### 3. Add documents

Place supported documents in `docs/`:

- `.pdf`
- `.docx`
- `.txt`

### 4. Ingest documents

```bash
python main.py
```

The web UI can also re-ingest documents after upload.

### 5. Start the web UI

```bash
uvicorn api:app --reload --port 8000
```

Open `http://127.0.0.1:8000/`.

The UI supports chat, document upload, document delete, re-ingestion, system health, and dashboard stats.

### 6. Optional terminal chat

```bash
python chat.py
```

Terminal commands:

- `trace` - show the agent trace for the last answer
- `clear` - clear conversation history for the terminal session
- `quit` - exit the chat

### 7. Run tests

```bash
pytest tests/ -v
```

## Agent Architecture

```text
User Query
    |
Memory Agent        -> loads conversation history for the session
    |
Orchestrator        -> converts the query into a step-by-step execution plan
    |
Retriever Agent     -> fetches relevant document chunks from ChromaDB
    |
Analyst Agent       -> drafts a source-cited answer
    |
Verifier Agent      -> checks grounding and flags low-confidence answers
    |
Final Answer + Logs
```

## Project Structure

```text
knowledge-ops-agent/
|-- agents/           # Specialized agents
|-- graph/            # LangGraph orchestration
|-- ingest/           # Document loading and embeddings
|-- guardrails/       # Input validation and retrieval quality checks
|-- eval/             # Logs and observability helpers
|-- tests/            # Unit tests
|-- templates/        # Responsive web UI
|-- docs/             # Source documents
|-- api.py            # FastAPI server and web endpoints
|-- main.py           # Single-query demo entry point
|-- chat.py           # Interactive terminal chat
|-- requirements.txt  # Python dependencies
`-- README.md
```

## API Endpoints

- `GET /` - serves the responsive web UI
- `GET /health` - health and configuration status
- `POST /api/chat` - asks the agent a question
- `GET /api/stats` - dashboard statistics from evaluation logs
- `GET /api/logs` - recent evaluation log entries
- `GET /api/documents` - list uploaded documents
- `POST /api/upload` - upload a PDF, DOCX, or TXT file
- `POST /api/ingest` - rebuild the vector store from `docs/`
- `DELETE /api/documents/{filename}` - delete a document

## Evaluation Logs

Every query appends a structured entry to `eval/logs.json` with:

- Agent trace
- Execution plan
- Retrieval scores
- Grounding score
- Flagged status
- Source files used
- Final answer preview

## Notes

- `chroma_db/`, `__pycache__/`, and `.pytest_cache/` are generated artifacts.
- Re-ingest after adding or deleting documents so the vector store matches `docs/`.
- Keep `.env` private because it contains API keys.
