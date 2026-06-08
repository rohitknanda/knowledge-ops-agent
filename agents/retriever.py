import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma(
        persist_directory=os.getenv("CHROMA_DB_PATH", "./chroma_db"),
        embedding_function=embeddings,
        collection_metadata={"hnsw:space": "cosine"},
    )


def retriever_agent(state: dict) -> dict:
    threshold = float(os.getenv("CONFIDENCE_THRESHOLD", 0.6))
    try:
        vectorstore = load_vectorstore()
        results = vectorstore.similarity_search_with_score(
            state["query"], k=5
        )
    except Exception as e:
        state["trace"].append(f"Retriever ERROR: {str(e)}")
        state["retrieved_docs"] = []
        state["retrieval_scores"] = []
        return state

    filtered_docs = []
    scores = []
    for doc, raw_score in results:
        similarity = round(1 - raw_score, 3)
        if similarity >= threshold:
            filtered_docs.append({
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", 0),
                "score": similarity,
            })
            scores.append(similarity)

    state["retrieved_docs"] = filtered_docs
    state["retrieval_scores"] = scores
    state["trace"].append(
        f"Retriever: {len(filtered_docs)} docs found (threshold={threshold})"
    )
    return state