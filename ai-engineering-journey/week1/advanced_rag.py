import os
import json
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)

llm_creative = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

print("Loading models...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("✅ Models ready\n")


# ============================================
# KNOWLEDGE BASE
# Richer content to stress-test RAG patterns
# ============================================

DOCUMENTS = [
    {
        "id": "1",
        "text": "Flutter is Google's UI toolkit for building natively compiled applications for mobile, web, and desktop from a single codebase using the Dart programming language.",
        "source": "flutter_docs", "category": "mobile"
    },
    {
        "id": "2",
        "text": "LangChain is a framework for developing applications powered by large language models. It provides tools for chaining LLM calls, managing memory, and building RAG pipelines.",
        "source": "langchain_docs", "category": "ai"
    },
    {
        "id": "3",
        "text": "RAG stands for Retrieval Augmented Generation. It combines a retrieval system that fetches relevant documents with a language model that generates answers based on those documents.",
        "source": "ai_concepts", "category": "ai"
    },
    {
        "id": "4",
        "text": "Vector databases store high-dimensional vectors and enable fast similarity search. Popular options include Pinecone, Weaviate, ChromaDB, and Qdrant.",
        "source": "ai_concepts", "category": "ai"
    },
    {
        "id": "5",
        "text": "Fine-tuning adapts a pre-trained model to a specific task by training it further on a smaller domain-specific dataset. It changes the model's weights permanently.",
        "source": "ml_concepts", "category": "ml"
    },
    {
        "id": "6",
        "text": "Prompt engineering is the practice of designing and optimizing input prompts to get desired outputs from language models without changing the model's weights.",
        "source": "ai_concepts", "category": "ai"
    },
    {
        "id": "7",
        "text": "FastAPI is a modern Python web framework for building APIs. It is fast, supports async, auto-generates documentation, and uses Pydantic for data validation.",
        "source": "backend_docs", "category": "backend"
    },
    {
        "id": "8",
        "text": "BLoC pattern in Flutter stands for Business Logic Component. It separates UI from business logic using streams and sinks for state management.",
        "source": "flutter_docs", "category": "mobile"
    },
    {
        "id": "9",
        "text": "Transformer architecture uses self-attention mechanisms to process sequences in parallel. It is the foundation of all modern LLMs including GPT, Claude, and Gemini.",
        "source": "ml_concepts", "category": "ml"
    },
    {
        "id": "10",
        "text": "Docker containers package applications with all dependencies ensuring consistent behavior across development, testing, and production environments.",
        "source": "devops_docs", "category": "devops"
    },
    {
        "id": "11",
        "text": "Embeddings are dense vector representations of text that capture semantic meaning. Similar texts have similar vectors measured by cosine similarity.",
        "source": "ai_concepts", "category": "ai"
    },
    {
        "id": "12",
        "text": "Riverpod is a reactive state management library for Flutter that improves upon Provider with better testability, compile-time safety, and no BuildContext dependency.",
        "source": "flutter_docs", "category": "mobile"
    },
]


# ============================================
# PATTERN 1 — QUERY REWRITING
# Users ask bad questions. Rewrite them first.
# This single pattern improves RAG accuracy 30-40%
# ============================================

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a search query optimizer.
    Given a user's question, rewrite it into 3 different search queries that would
    retrieve the most relevant documents from a knowledge base.
    
    Rules:
    - Each query should approach the topic differently
    - Use technical terms where appropriate
    - Keep each query under 15 words
    - Return ONLY a JSON array of 3 strings, nothing else
    
    Example input: "how do i make my app remember stuff"
    Example output: ["state management in Flutter", "persistent storage Flutter app", "saving data locally mobile application"]
    """),
    ("human", "Rewrite this query: {query}")
])


def rewrite_query(query: str) -> list:
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    result = chain.invoke({"query": query})

    try:
        # Clean and parse
        result = result.strip()
        if result.startswith("```"):
            result = result.split("```")[1]
            if result.startswith("json"):
                result = result[4:]
        queries = json.loads(result)
        return [query] + queries  # Original + 3 rewrites
    except Exception:
        return [query]  # Fallback to original if parsing fails


def search_with_rewriting(query: str, docs: list) -> list:
    """
    Multi-query retrieval:
    1. Rewrite query into multiple versions
    2. Search with each version
    3. Combine and deduplicate results
    """
    print(f"\n🔄 Query Rewriting for: '{query}'")
    queries = rewrite_query(query)

    print(f"Generated {len(queries)} queries:")
    for i, q in enumerate(queries):
        label = "(original)" if i == 0 else f"(rewrite {i})"
        print(f"  {i+1}. {q} {label}")

    # Embed all queries
    all_results = {}
    texts = [doc["text"] for doc in docs]
    doc_vectors = embedder.encode(texts)

    for q in queries:
        q_vector = embedder.encode([q])
        scores = cosine_similarity(q_vector, doc_vectors)[0]

        # Take top 3 per query
        top_indices = np.argsort(scores)[::-1][:3]
        for idx in top_indices:
            doc_id = docs[idx]["id"]
            # Keep highest score if doc appears in multiple query results
            if doc_id not in all_results or scores[idx] > all_results[doc_id]["score"]:
                all_results[doc_id] = {
                    "doc": docs[idx],
                    "score": float(scores[idx])
                }

    # Sort by score and return top results
    sorted_results = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
    return [(r["doc"], r["score"]) for r in sorted_results[:5]]


# ============================================
# PATTERN 2 — RERANKING
# First retrieval is fast but rough.
# Reranking re-scores with a more powerful model.
# Two-stage retrieval = speed + accuracy
# ============================================

def rerank_results(query: str, candidates: list) -> list:
    """
    CrossEncoder reranking:
    - Takes query + each candidate
    - Scores them TOGETHER (understands relationship)
    - Much more accurate than embedding similarity alone
    - Slower — only run on top candidates, not full DB
    """
    print(f"\n📊 Reranking {len(candidates)} candidates...")

    # Prepare pairs for cross-encoder
    pairs = [(query, doc["text"]) for doc in candidates]
    scores = reranker.predict(pairs)

    # Combine docs with reranker scores
    ranked = sorted(
        zip(candidates, scores),
        key=lambda x: x[1],
        reverse=True
    )

    print("Reranked results:")
    for doc, score in ranked:
        print(f"  [{score:.3f}] {doc['text'][:70]}...")

    return [(doc, float(score)) for doc, score in ranked]


def two_stage_retrieval(query: str, docs: list, initial_k=8, final_k=3):
    """
    Stage 1: Fast embedding search — retrieve top 8
    Stage 2: Slow reranker — rerank to get best 3
    This is how production RAG systems work
    """
    print(f"\n{'='*50}")
    print(f"TWO-STAGE RETRIEVAL for: '{query}'")
    print('='*50)

    # Stage 1 — Fast embedding search
    print("\n📡 Stage 1: Embedding search (fast)...")
    texts = [doc["text"] for doc in docs]
    doc_vectors = embedder.encode(texts)
    q_vector = embedder.encode([query])
    scores = cosine_similarity(q_vector, doc_vectors)[0]
    top_indices = np.argsort(scores)[::-1][:initial_k]
    candidates = [docs[i] for i in top_indices]

    print(f"Retrieved {len(candidates)} candidates:")
    for i, doc in enumerate(candidates):
        print(f"  {i+1}. [{scores[top_indices[i]]:.3f}] {doc['text'][:60]}...")

    # Stage 2 — Accurate reranker
    reranked = rerank_results(query, candidates)

    final = reranked[:final_k]
    print(f"\n✅ Final top {final_k} after reranking:")
    for doc, score in final:
        print(f"  [{score:.3f}] {doc['text'][:70]}...")

    return final


# ============================================
# PATTERN 3 — HYBRID SEARCH
# BM25 (keyword) + Embeddings (semantic)
# Combined score beats either alone
# ============================================

class HybridSearchEngine:
    def __init__(self, docs: list):
        self.docs = docs
        self.texts = [doc["text"] for doc in docs]

        # BM25 setup — tokenize all documents
        tokenized = [text.lower().split() for text in self.texts]
        self.bm25 = BM25Okapi(tokenized)

        # Embedding setup
        print("⏳ Building embedding index...")
        self.doc_vectors = embedder.encode(self.texts)
        print("✅ Hybrid search engine ready")

    def keyword_scores(self, query: str) -> np.ndarray:
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)
        # Normalize to 0-1
        if scores.max() > 0:
            scores = scores / scores.max()
        return scores

    def semantic_scores(self, query: str) -> np.ndarray:
        q_vector = embedder.encode([query])
        scores = cosine_similarity(q_vector, self.doc_vectors)[0]
        return scores

    def hybrid_search(self, query: str, top_k=4, keyword_weight=0.3, semantic_weight=0.7):
        """
        Combine keyword and semantic scores.
        70/30 split is the standard starting point.
        Tune based on your data and use case.
        """
        kw_scores = self.keyword_scores(query)
        sem_scores = self.semantic_scores(query)

        # Weighted combination
        combined = (keyword_weight * kw_scores) + (semantic_weight * sem_scores)
        top_indices = np.argsort(combined)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "doc": self.docs[idx],
                "combined_score": float(combined[idx]),
                "keyword_score": float(kw_scores[idx]),
                "semantic_score": float(sem_scores[idx])
            })
        return results

    def compare_all(self, query: str):
        print(f"\n{'='*60}")
        print(f"HYBRID SEARCH COMPARISON: '{query}'")
        print('='*60)

        kw_scores = self.keyword_scores(query)
        sem_scores = self.semantic_scores(query)

        kw_top = np.argsort(kw_scores)[::-1][:3]
        sem_top = np.argsort(sem_scores)[::-1][:3]

        print("\n🔤 Keyword only (BM25):")
        for idx in kw_top:
            print(f"  [{kw_scores[idx]:.3f}] {self.docs[idx]['text'][:70]}...")

        print("\n🧠 Semantic only:")
        for idx in sem_top:
            print(f"  [{sem_scores[idx]:.3f}] {self.docs[idx]['text'][:70]}...")

        print("\n⚡ Hybrid (30% keyword + 70% semantic):")
        hybrid = self.hybrid_search(query)
        for r in hybrid:
            print(f"  [{r['combined_score']:.3f}] (kw:{r['keyword_score']:.2f} sem:{r['semantic_score']:.2f}) {r['doc']['text'][:60]}...")


# ============================================
# PATTERN 4 — PARENT CHILD CHUNKING
# Small chunks for precise retrieval
# Large chunks for rich context generation
# This solves the chunk-size dilemma
# ============================================

LONG_DOCUMENT = """
INTRODUCTION TO AI ENGINEERING

AI Engineering is an emerging discipline that bridges software engineering and artificial intelligence. 
Unlike traditional ML engineering which focuses on building and training models, AI engineers focus on 
integrating existing AI models into production systems and building products around them.

CORE SKILLS OF AN AI ENGINEER

The primary skill of an AI engineer is prompt engineering — the ability to design system prompts and 
user prompts that reliably produce the desired output from a language model. This includes techniques 
like chain-of-thought prompting, few-shot learning, and structured output generation.

The second core skill is RAG — Retrieval Augmented Generation. AI engineers build systems that 
connect language models to external knowledge bases, allowing them to answer questions about 
proprietary or recent information that the model was not trained on.

The third skill is agent development — building systems where the AI can take actions, use tools, 
browse the web, write and execute code, and complete multi-step tasks autonomously.

TOOLS AND FRAMEWORKS

LangChain is the most popular framework for building LLM applications. It provides abstractions for 
chains, memory, retrieval, and agents. LangGraph extends LangChain with graph-based agent workflows.

Vector databases like Pinecone, Weaviate, and ChromaDB are essential for RAG systems. They store 
document embeddings and enable fast semantic search across millions of documents.

FastAPI is the standard for building AI backends. Its async support and automatic documentation 
make it ideal for serving AI models and building APIs around LLM functionality.

CAREER PATH

AI engineers typically come from software engineering backgrounds. The transition involves learning 
Python deeply, understanding how LLMs work conceptually, and building practical experience with 
the tools mentioned above. The field is growing rapidly with salaries 20-40% above traditional 
software engineering roles.
"""


def create_parent_child_chunks(text: str, parent_size=500, child_size=150, overlap=20):
    """
    Parent chunks: larger, used for generation context
    Child chunks: smaller, used for precise retrieval

    Strategy:
    - Index child chunks for retrieval (more precise)
    - When child chunk matches, return its parent (more context)
    """
    words = text.split()
    parents = []
    children = []

    # Create parent chunks
    parent_step = parent_size - overlap
    for i in range(0, len(words), parent_step):
        chunk = " ".join(words[i:i + parent_size])
        if chunk.strip():
            parents.append({
                "id": f"parent_{len(parents)}",
                "text": chunk,
                "start_word": i
            })

    # Create child chunks and link to parent
    child_step = child_size - overlap
    for i in range(0, len(words), child_step):
        chunk = " ".join(words[i:i + child_size])
        if chunk.strip():
            # Find which parent this child belongs to
            parent_idx = i // parent_step
            parent_idx = min(parent_idx, len(parents) - 1)

            children.append({
                "id": f"child_{len(children)}",
                "text": chunk,
                "parent_id": parents[parent_idx]["id"]
            })

    return parents, children


def parent_child_retrieval_demo():
    print("\n" + "="*60)
    print("PATTERN 4 — PARENT-CHILD CHUNKING")
    print("="*60)

    parents, children = create_parent_child_chunks(LONG_DOCUMENT)

    print(f"\n📄 Document split into:")
    print(f"   {len(parents)} parent chunks (~500 words each)")
    print(f"   {len(children)} child chunks (~150 words each)")

    # Index child chunks for retrieval
    child_texts = [c["text"] for c in children]
    child_vectors = embedder.encode(child_texts)

    query = "What tools do AI engineers use?"
    q_vector = embedder.encode([query])
    scores = cosine_similarity(q_vector, child_vectors)[0]

    top_child_idx = np.argmax(scores)
    matched_child = children[top_child_idx]
    parent_id = matched_child["parent_id"]

    # Find the parent
    matched_parent = next(p for p in parents if p["id"] == parent_id)

    print(f"\n🔍 Query: '{query}'")
    print(f"\n📌 Matched child chunk (used for retrieval):")
    print(f"   Score: {scores[top_child_idx]:.3f}")
    print(f"   Text: {matched_child['text'][:200]}...")

    print(f"\n📖 Returned parent chunk (used for generation):")
    print(f"   Contains more context for better answers")
    print(f"   Text: {matched_parent['text'][:300]}...")

    print("\n\n💡 KEY INSIGHT:")
    print("   Small chunks = precise retrieval (find the right spot)")
    print("   Large chunks = rich context (enough info to answer well)")
    print("   This beats fixed-size chunking in almost every benchmark")


# ============================================
# FINE-TUNING vs RAG — When to use what
# Most engineers get this wrong
# ============================================

def fine_tuning_vs_rag_explainer():
    print("\n" + "="*60)
    print("FINE-TUNING vs RAG — DECISION FRAMEWORK")
    print("="*60)

    scenarios = [
        {
            "scenario": "Build a chatbot that answers questions about company HR policies",
            "rag_score": 9,
            "finetune_score": 3,
            "recommendation": "RAG",
            "reason": "Documents change frequently, RAG updates without retraining. Fine-tuning would need retraining every policy update."
        },
        {
            "scenario": "Make the model always respond in a specific JSON format",
            "rag_score": 4,
            "finetune_score": 8,
            "recommendation": "Fine-tuning (or strong prompting first)",
            "reason": "Style/format consistency is learned behavior. Fine-tuning bakes it in. But try structured output prompting first — often good enough."
        },
        {
            "scenario": "Model needs deep knowledge of a niche programming language",
            "rag_score": 5,
            "finetune_score": 8,
            "recommendation": "Fine-tuning",
            "reason": "Deep syntactic knowledge needs to be in weights. RAG can supplement but can't replace learned language understanding."
        },
        {
            "scenario": "Customer support bot for a SaaS product",
            "rag_score": 9,
            "finetune_score": 4,
            "recommendation": "RAG",
            "reason": "Product docs, pricing, and policies change. RAG keeps answers current without expensive retraining."
        },
        {
            "scenario": "Model that writes in a very specific brand voice",
            "rag_score": 3,
            "finetune_score": 9,
            "recommendation": "Fine-tuning",
            "reason": "Tone and style are deeply learned. RAG can provide examples but fine-tuning on brand content consistently produces better voice."
        },
        {
            "scenario": "Q&A over 10,000 research papers",
            "rag_score": 10,
            "finetune_score": 2,
            "recommendation": "RAG",
            "reason": "10,000 papers won't fit in a model's weights meaningfully. RAG retrieves relevant papers at query time. This is literally what RAG was invented for."
        },
    ]

    for s in scenarios:
        print(f"\n📋 Scenario: {s['scenario']}")
        rag_bar = "█" * s["rag_score"]
        ft_bar = "█" * s["finetune_score"]
        print(f"   RAG score:       {s['rag_score']}/10 {rag_bar}")
        print(f"   Fine-tune score: {s['finetune_score']}/10 {ft_bar}")
        print(f"   ✅ Recommendation: {s['recommendation']}")
        print(f"   💡 Why: {s['reason']}")

    print("\n\n" + "="*60)
    print("THE SIMPLE DECISION RULE")
    print("="*60)
    print("""
    Use RAG when:
    ✅ Knowledge changes frequently
    ✅ You need citations/sources
    ✅ Data is too large for context window
    ✅ You need to update knowledge without retraining
    ✅ Budget is limited (no GPU training costs)

    Use Fine-tuning when:
    ✅ You need specific output FORMAT or STYLE
    ✅ Domain has unique syntax/language (medical, legal, code)
    ✅ You have 100s of high-quality examples
    ✅ Latency matters (no retrieval step)
    ✅ Behavior needs to be deeply consistent

    In practice: 80% of problems are solved by RAG + good prompting.
    Fine-tune only when you've exhausted prompt engineering first.
    """)


# ============================================
# FULL ADVANCED RAG PIPELINE
# Combines all 4 patterns together
# This is production-grade RAG
# ============================================

def advanced_rag_pipeline(query: str, docs: list) -> dict:
    print(f"\n{'='*60}")
    print(f"ADVANCED RAG PIPELINE")
    print(f"Query: '{query}'")
    print('='*60)

    # Step 1 — Query rewriting
    print("\n[1/4] Rewriting query...")
    queries = rewrite_query(query)
    print(f"  Generated {len(queries)} query variants")

    # Step 2 — Hybrid search with all query variants
    print("\n[2/4] Hybrid search...")
    engine = HybridSearchEngine(docs)
    all_candidates = {}

    for q in queries:
        results = engine.hybrid_search(q, top_k=5)
        for r in results:
            doc_id = r["doc"]["id"]
            if doc_id not in all_candidates or r["combined_score"] > all_candidates[doc_id]["score"]:
                all_candidates[doc_id] = {
                    "doc": r["doc"],
                    "score": r["combined_score"]
                }

    candidates = [v["doc"] for v in sorted(
        all_candidates.values(),
        key=lambda x: x["score"],
        reverse=True
    )[:8]]
    print(f"  Retrieved {len(candidates)} unique candidates")

    # Step 3 — Reranking
    print("\n[3/4] Reranking candidates...")
    reranked = rerank_results(query, candidates)
    final_docs = [doc for doc, score in reranked[:4]]

    # Step 4 — Generate answer
    print("\n[4/4] Generating answer...")
    context = "\n\n".join([
        f"[{doc['source']}] {doc['text']}"
        for doc in final_docs
    ])

    prompt = ChatPromptTemplate.from_messages([
        ("system", """Answer based ONLY on the context. Be concise and accurate.
        Cite sources. If answer not in context say so.
        
        Context:
        {context}"""),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})

    return {
        "answer": answer,
        "sources": list(set([doc["source"] for doc in final_docs])),
        "pipeline": ["query_rewriting", "hybrid_search", "reranking", "generation"]
    }


# ============================================
# Main App
# ============================================

def main():
    print("="*60)
    print("   ADVANCED RAG PATTERNS")
    print("="*60)
    print("\n  1. Query rewriting demo")
    print("  2. Two-stage retrieval (embedding + reranking)")
    print("  3. Hybrid search comparison")
    print("  4. Parent-child chunking")
    print("  5. Fine-tuning vs RAG decision framework")
    print("  6. Full advanced RAG pipeline (all patterns)")
    print("  7. Interactive Q&A with advanced RAG")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        queries = [
            "how do i save data in flutter",
            "whats the difference between rag and fine tuning",
            "how to make an api in python"
        ]
        for q in queries:
            rewrites = rewrite_query(q)
            print(f"\nOriginal: {q}")
            for i, r in enumerate(rewrites[1:], 1):
                print(f"  Rewrite {i}: {r}")

    elif choice == "2":
        queries = [
            "state management Flutter",
            "how does RAG work",
            "vector database options"
        ]
        for q in queries:
            two_stage_retrieval(q, DOCUMENTS)
            input("\n⏎ Press Enter for next query...")

    elif choice == "3":
        engine = HybridSearchEngine(DOCUMENTS)
        test_queries = [
            "BLoC Riverpod Flutter state",
            "language model architecture attention",
            "containerize deploy application"
        ]
        for q in test_queries:
            engine.compare_all(q)
            input("\n⏎ Press Enter for next query...")

    elif choice == "4":
        parent_child_retrieval_demo()

    elif choice == "5":
        fine_tuning_vs_rag_explainer()

    elif choice == "6":
        test_queries = [
            "What framework should I use to build LLM apps?",
            "How is RAG different from fine tuning?",
            "What tools do AI engineers need to know?"
        ]
        for q in test_queries:
            result = advanced_rag_pipeline(q, DOCUMENTS)
            print(f"\n✅ Answer: {result['answer']}")
            print(f"📚 Sources: {result['sources']}")
            input("\n⏎ Press Enter for next query...")

    elif choice == "7":
        print("\n✅ Advanced RAG ready! Ask anything about AI engineering.\n")
        engine = HybridSearchEngine(DOCUMENTS)

        while True:
            query = input("You: ").strip()
            if not query:
                continue
            if query.lower() == "quit":
                break
            result = advanced_rag_pipeline(query, DOCUMENTS)
            print(f"\n🤖 {result['answer']}")
            print(f"📚 Sources: {result['sources']}\n")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()