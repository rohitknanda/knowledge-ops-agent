# Enterprise Knowledge Ops Agent

Multi-agent AI system jo enterprise documents se complex questions answer karta hai.

## Quick Start

### 1. Dependencies install karo
```bash
pip install -r requirements.txt
```

### 2. .env file setup karo
`.env` file mein apni Azure OpenAI keys daalo:
```
AZURE_OPENAI_API_KEY=your_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
```

### 3. Documents add karo
Apne enterprise documents (PDF/DOCX/TXT) `docs/` folder mein daalo.

### 4. First time: Documents ingest karo
`main.py` mein `ingest_documents()` line uncomment karo aur run karo:
```bash
python main.py
```

### 5. Query run karo
```bash
python main.py
```

### 6. Tests run karo
```bash
pytest tests/ -v
```

## Agent Architecture

```
User Query
    ↓
Memory Agent      → conversation history load
    ↓
Orchestrator      → query ko plan mein convert karo
    ↓
Retriever Agent   → Vector DB se relevant docs
    ↓
Analyst Agent     → cross-document reasoning
    ↓
Verifier Agent    → grounding check + guardrails
    ↓
Final Answer + Logs
```

## Project Structure

```
knowledge-ops-agent/
├── agents/           ← 5 specialized agents
├── graph/            ← LangGraph orchestration
├── ingest/           ← Document loading + embeddings
├── guardrails/       ← Input validation + safety
├── eval/             ← Logging + observability
├── tests/            ← Unit tests
├── docs/             ← Your enterprise documents (add here)
├── main.py           ← Entry point
├── .env              ← API keys (do not commit!)
└── requirements.txt
```

## Evaluation Logs

Har query ke baad `eval/logs.json` mein structured log save hota hai:
- Agent trace (kaun sa agent kab chala)
- Retrieval scores
- Grounding score
- Flagged status
- Sources used
