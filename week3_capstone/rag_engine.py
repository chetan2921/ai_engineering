import json
import time
import numpy as np
from typing import Optional
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from pinecone import Pinecone, ServerlessSpec
import config


# ── Model Loading ────────────────────────────

print("⏳ Loading AI models...")
embedder = SentenceTransformer(config.EMBEDDING_MODEL)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
llm = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model=config.LLM_MODEL,
    temperature=0
)
print("✅ Models loaded")


# ── Pinecone Setup ───────────────────────────

def get_pinecone_index():
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    existing = [idx.name for idx in pc.list_indexes()]

    if config.PINECONE_INDEX not in existing:
        print(f"Creating index: {config.PINECONE_INDEX}")
        pc.create_index(
            name=config.PINECONE_INDEX,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )

    return pc.Index(config.PINECONE_INDEX)


index = get_pinecone_index()


# ── Ingestion ────────────────────────────────

def ingest_documents(documents: list) -> dict:
    """Embed and upsert documents into Pinecone"""
    texts = [doc["text"] for doc in documents]
    vectors_list = embedder.encode(texts).tolist()

    pinecone_vectors = []
    for doc, vector in zip(documents, vectors_list):
        pinecone_vectors.append({
            "id": str(doc["id"]),
            "values": vector,
            "metadata": {
                "text": doc["text"],
                "source": doc.get("source", "unknown"),
                "category": doc.get("category", "general")
            }
        })

    # Batch upsert
    batch_size = 100
    for i in range(0, len(pinecone_vectors), batch_size):
        index.upsert(vectors=pinecone_vectors[i:i + batch_size])

    stats = index.describe_index_stats()
    return {
        "ingested": len(documents),
        "total": stats.total_vector_count
    }


def ingest_text_file(content: str, source: str) -> dict:
    """Chunk a large text and ingest it"""
    words = content.split()
    chunk_size = config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP
    chunks = []

    for i in range(0, len(words), chunk_size - overlap):
        chunk_text = " ".join(words[i:i + chunk_size])
        if chunk_text.strip():
            chunks.append({
                "id": f"{source}_{len(chunks)}",
                "text": chunk_text,
                "source": source,
                "category": "uploaded"
            })

    return ingest_documents(chunks)


# ── Query Rewriting ──────────────────────────

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Rewrite the query into 3 search variants.
    Return ONLY a JSON array of 3 strings. No explanation."""),
    ("human", "Query: {query}")
])


def rewrite_query(query: str) -> list:
    try:
        chain = REWRITE_PROMPT | llm | StrOutputParser()
        result = chain.invoke({"query": query})
        result = result.strip().strip("```json").strip("```").strip()
        variants = json.loads(result)
        return [query] + variants
    except Exception:
        return [query]


# ── Retrieval ────────────────────────────────

def retrieve_from_pinecone(query: str, top_k: int, filter_source: Optional[str] = None) -> list:
    q_vector = embedder.encode([query]).tolist()[0]
    filter_dict = {"source": {"$eq": filter_source}} if filter_source else None

    results = index.query(
        vector=q_vector,
        top_k=top_k,
        include_metadata=True,
        filter=filter_dict
    )
    return results.matches


def hybrid_retrieve(
    queries: list,
    cached_docs: list,
    top_k: int = 8,
    filter_source: Optional[str] = None
) -> list:
    """
    Combine Pinecone semantic search with BM25 keyword search.
    cached_docs = recently retrieved docs for BM25 scoring.
    """
    all_matches = {}

    for q in queries:
        matches = retrieve_from_pinecone(q, top_k, filter_source)
        for m in matches:
            if m.id not in all_matches or m.score > all_matches[m.id]["score"]:
                all_matches[m.id] = {
                    "id": m.id,
                    "text": m.metadata["text"],
                    "source": m.metadata["source"],
                    "category": m.metadata.get("category", "general"),
                    "score": m.score
                }

    return sorted(all_matches.values(), key=lambda x: x["score"], reverse=True)


# ── Reranking ────────────────────────────────

def rerank(query: str, candidates: list, top_k: int = 4) -> list:
    if not candidates:
        return []

    pairs = [(query, c["text"]) for c in candidates]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )
    return [{"doc": doc, "rerank_score": float(score)} for doc, score in ranked[:top_k]]


# ── Generation ───────────────────────────────

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant.
Answer ONLY based on the provided context.
If the answer is not in the context, say: "I don't have that information in my knowledge base."
Always cite which source your answer comes from.
Be concise and accurate.

Context:
{context}"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])


def generate_answer(question: str, docs: list, history: list = []) -> str:
    context_parts = []
    for doc in docs:
        d = doc["doc"] if "doc" in doc else doc
        context_parts.append(f"[{d['source']}] {d['text']}")

    context = "\n\n---\n\n".join(context_parts)
    chain = RAG_PROMPT | llm | StrOutputParser()
    return chain.invoke({
        "context": context,
        "history": history,
        "question": question
    })


# ── Full RAG Pipeline ────────────────────────

def run_rag_pipeline(
    question: str,
    filter_source: Optional[str] = None,
    use_reranking: bool = True,
    use_query_rewriting: bool = True,
    top_k: int = 4,
    history: list = []
) -> dict:
    start = time.time()

    # Step 1 — Query rewriting
    queries = rewrite_query(question) if use_query_rewriting else [question]

    # Step 2 — Retrieve
    candidates = hybrid_retrieve(queries, [], top_k * 2, filter_source)

    # Step 3 — Rerank
    if use_reranking and candidates:
        final_docs = rerank(question, candidates, top_k)
        sources = [
            {
                "source": r["doc"]["source"],
                "category": r["doc"].get("category"),
                "score": r["rerank_score"]
            }
            for r in final_docs
        ]
    else:
        final_docs = [{"doc": c, "rerank_score": c["score"]} for c in candidates[:top_k]]
        sources = [
            {
                "source": c["source"],
                "category": c.get("category"),
                "score": c["score"]
            }
            for c in candidates[:top_k]
        ]

    if not final_docs:
        return {
            "answer": "I don't have relevant information in my knowledge base.",
            "sources": [],
            "top_sources": [],
            "chunks_used": 0,
            "query_variants": queries,
            "processing_time_ms": (time.time() - start) * 1000
        }

    # Step 4 — Generate
    answer = generate_answer(question, final_docs, history)

    return {
        "answer": answer,
        "sources": list(set([s["source"] for s in sources])),
        "top_sources": sources,
        "chunks_used": len(final_docs),
        "query_variants": queries,
        "processing_time_ms": (time.time() - start) * 1000
    }


def get_index_stats() -> dict:
    stats = index.describe_index_stats()
    return {"total_vectors": stats.total_vector_count}