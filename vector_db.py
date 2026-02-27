import os
import json
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from pinecone import Pinecone, ServerlessSpec
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ============================================
# LESSON 1 — What ARE embeddings?
# Before using them, understand them visually
# This lesson shows you embeddings are just
# lists of numbers representing meaning
# ============================================

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embeddings_visual_demo():
    print("\n" + "="*60)
    print("LESSON 1 — WHAT ARE EMBEDDINGS?")
    print("="*60)

    sentences = [
        "I love programming in Python",
        "Python is my favorite coding language",
        "I enjoy building software applications",
        "The weather today is sunny and warm",
        "It's a beautiful day outside",
        "Machine learning is a subset of AI",
        "Deep learning uses neural networks",
        "Flutter is a mobile development framework",
        "React Native is used for mobile apps",
    ]

    print("\nConverting sentences to vectors...")
    vectors = model.encode(sentences)

    print(f"\n📐 Each sentence becomes a vector of {len(vectors[0])} numbers")
    print(f"   Example — first 5 numbers of sentence 1:")
    print(f"   {vectors[0][:5].tolist()}")

    # Calculate similarity between all pairs
    similarity_matrix = cosine_similarity(vectors)

    print("\n\n🔍 SIMILARITY SCORES (1.0 = identical meaning, 0.0 = unrelated)")
    print("-"*60)

    # Show interesting pairs
    pairs = [
        (0, 1, "Python sentences"),
        (3, 4, "Weather sentences"),
        (6, 7, "ML/AI sentences"),
        (7, 8, "Mobile dev sentences"),
        (0, 3, "Python vs Weather"),
        (6, 7, "Deep learning vs Flutter"),
    ]

    for i, j, label in pairs:
        score = similarity_matrix[i][j]
        bar = "█" * int(score * 20)
        print(f"\n{label}:")
        print(f"  A: {sentences[i][:50]}")
        print(f"  B: {sentences[j][:50]}")
        print(f"  Similarity: {score:.3f} {bar}")

    print("\n\n💡 KEY INSIGHT:")
    print("   Similar MEANING = similar vectors = high similarity score")
    print("   This works even if the exact words are different!")
    print("   THIS is why semantic search beats keyword search")


# ============================================
# LESSON 2 — Semantic Search vs Keyword Search
# Show exactly why embeddings are better
# ============================================

KNOWLEDGE_BASE = [
    {"id": "1", "text": "Employees get 24 days of paid vacation per year", "source": "hr_policy"},
    {"id": "2", "text": "The office is located in Bangalore, India", "source": "company_info"},
    {"id": "3", "text": "Python and JavaScript are the primary backend languages", "source": "tech_stack"},
    {"id": "4", "text": "Health insurance covers family members including spouse and children", "source": "benefits"},
    {"id": "5", "text": "Performance reviews happen every April with average 12% salary increase", "source": "hr_policy"},
    {"id": "6", "text": "Remote work is allowed 3 days per week with core hours 10am-4pm", "source": "hr_policy"},
    {"id": "7", "text": "Flutter is used for mobile app development across iOS and Android", "source": "tech_stack"},
    {"id": "8", "text": "Annual bonus can be up to 20% of CTC based on performance rating", "source": "compensation"},
    {"id": "9", "text": "New employees receive Rs 15,000 equipment allowance for home office setup", "source": "benefits"},
    {"id": "10", "text": "The company uses AWS for cloud infrastructure and Kubernetes for orchestration", "source": "tech_stack"},
]


def keyword_search(query: str, docs: list) -> list:
    """Old way — just match keywords"""
    query_words = set(query.lower().split())
    results = []
    for doc in docs:
        doc_words = set(doc["text"].lower().split())
        overlap = len(query_words & doc_words)
        if overlap > 0:
            results.append((doc, overlap))
    results.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in results[:3]]


def semantic_search(query: str, docs: list, top_k=3) -> list:
    """New way — match meaning"""
    query_vector = model.encode([query])
    doc_vectors = model.encode([doc["text"] for doc in docs])
    scores = cosine_similarity(query_vector, doc_vectors)[0]
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(docs[i], float(scores[i])) for i in top_indices]


def compare_search_methods():
    print("\n" + "="*60)
    print("LESSON 2 — SEMANTIC vs KEYWORD SEARCH")
    print("="*60)

    # These queries intentionally use DIFFERENT words than the docs
    # Keyword search will fail, semantic search will succeed
    test_queries = [
        "How many days off do I get?",           # Docs say "vacation" not "days off"
        "Can I work from home?",                  # Docs say "remote work"
        "What's my pay raise each year?",         # Docs say "salary increase"
        "What tech stack does the company use?",  # Direct match — both should work
        "Medical coverage for my family",         # Docs say "health insurance"
    ]

    for query in test_queries:
        print(f"\n📝 Query: '{query}'")
        print("-"*50)

        keyword_results = keyword_search(query, KNOWLEDGE_BASE)
        semantic_results = semantic_search(query, KNOWLEDGE_BASE)

        print("🔤 KEYWORD SEARCH results:")
        if keyword_results:
            for r in keyword_results[:2]:
                print(f"   • {r['text'][:70]}...")
        else:
            print("   ❌ No results found")

        print("🧠 SEMANTIC SEARCH results:")
        for doc, score in semantic_results[:2]:
            print(f"   • [{score:.3f}] {doc['text'][:70]}...")

    print("\n\n💡 KEY INSIGHT:")
    print("   Keyword search fails when user uses different words than the docs")
    print("   Semantic search finds meaning — not just exact words")
    print("   This is why RAG uses embeddings, not CTRL+F")


# ============================================
# LESSON 3 — Pinecone Setup
# Real production vector database
# Scales to millions of vectors
# ============================================

def setup_pinecone(index_name="ai-engineering"):
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    # Create index if it doesn't exist
    existing = [idx.name for idx in pc.list_indexes()]

    if index_name not in existing:
        print(f"⏳ Creating Pinecone index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=384,  # all-MiniLM-L6-v2 outputs 384 dimensions
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print(f"✅ Index created")
    else:
        print(f"✅ Index '{index_name}' already exists")

    index = pc.Index(index_name)
    stats = index.describe_index_stats()
    print(f"📊 Index stats: {stats.total_vector_count} vectors stored")
    return index


# ============================================
# LESSON 4 — Upsert and Query Pinecone
# Upsert = insert + update (if ID exists, update it)
# ============================================

def upsert_documents(index, docs: list):
    print(f"\n⏳ Embedding and upserting {len(docs)} documents...")

    vectors = []
    texts = [doc["text"] for doc in docs]
    embeddings_list = model.encode(texts).tolist()

    for doc, embedding in zip(docs, embeddings_list):
        vectors.append({
            "id": doc["id"],
            "values": embedding,
            "metadata": {
                "text": doc["text"],
                "source": doc["source"]
            }
        })

    # Upsert in batches of 100 (Pinecone best practice)
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        index.upsert(vectors=batch)

    print(f"✅ Upserted {len(vectors)} vectors")


def query_pinecone(index, query: str, top_k=4, filter_source=None):
    query_vector = model.encode([query]).tolist()[0]

    filter_dict = None
    if filter_source:
        filter_dict = {"source": {"$eq": filter_source}}

    results = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
        filter=filter_dict
    )

    return results.matches


# ============================================
# LESSON 5 — Metadata Filtering
# This is what makes Pinecone powerful
# Filter by source, date, category, user_id etc
# before semantic search runs
# ============================================

def metadata_filtering_demo(index):
    print("\n" + "="*60)
    print("LESSON 5 — METADATA FILTERING")
    print("="*60)

    query = "What are my financial benefits?"

    print(f"\nQuery: '{query}'")

    print("\n🔍 Search ALL documents:")
    all_results = query_pinecone(index, query, top_k=4)
    for r in all_results:
        print(f"   [{r.score:.3f}] ({r.metadata['source']}) {r.metadata['text'][:60]}...")

    print("\n🔍 Search ONLY hr_policy documents:")
    hr_results = query_pinecone(index, query, top_k=4, filter_source="hr_policy")
    for r in hr_results:
        print(f"   [{r.score:.3f}] ({r.metadata['source']}) {r.metadata['text'][:60]}...")

    print("\n🔍 Search ONLY compensation documents:")
    comp_results = query_pinecone(index, query, top_k=4, filter_source="compensation")
    for r in comp_results:
        print(f"   [{r.score:.3f}] ({r.metadata['source']}) {r.metadata['text'][:60]}...")

    print("\n\n💡 KEY INSIGHT:")
    print("   Metadata filtering = search within a subset of your data")
    print("   Real use cases: search only user's own docs, search by date range,")
    print("   search by document type, search by department/team")


# ============================================
# PRODUCTION RAG WITH PINECONE
# Full pipeline — the real thing
# ============================================

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Answer based ONLY on the context below.
If the answer isn't in the context say "I don't have that information."
Always mention which source your answer comes from.

Context:
{context}"""),
    ("human", "{question}")
])


def pinecone_rag(index, question: str, filter_source=None) -> dict:
    # Retrieve
    matches = query_pinecone(index, question, top_k=4, filter_source=filter_source)

    if not matches:
        return {"answer": "No relevant documents found.", "sources": []}

    # Format context
    context_parts = []
    sources = []
    for m in matches:
        context_parts.append(
            f"[{m.metadata['source']}] {m.metadata['text']}"
        )
        sources.append(m.metadata["source"])

    context = "\n\n".join(context_parts)

    # Generate
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": answer,
        "sources": list(set(sources)),
        "chunks_used": len(matches),
        "top_score": matches[0].score if matches else 0
    }


# ============================================
# Main App
# ============================================

def main():
    print("="*60)
    print("   VECTOR DATABASES & EMBEDDINGS")
    print("="*60)
    print("\n  1. What are embeddings? (visual demo)")
    print("  2. Semantic vs Keyword search comparison")
    print("  3. Setup Pinecone + upsert documents")
    print("  4. Metadata filtering demo")
    print("  5. Production RAG with Pinecone (Q&A)")
    print("  6. Run ALL lessons in order")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        embeddings_visual_demo()

    elif choice == "2":
        compare_search_methods()

    elif choice == "3":
        index = setup_pinecone()
        upsert_documents(index, KNOWLEDGE_BASE)
        print("\n✅ Documents stored in Pinecone!")
        stats = index.describe_index_stats()
        print(f"📊 Total vectors: {stats.total_vector_count}")

    elif choice == "4":
        index = setup_pinecone()
        # Upsert first if empty
        stats = index.describe_index_stats()
        if stats.total_vector_count == 0:
            upsert_documents(index, KNOWLEDGE_BASE)
        metadata_filtering_demo(index)

    elif choice == "5":
        index = setup_pinecone()
        stats = index.describe_index_stats()
        if stats.total_vector_count == 0:
            upsert_documents(index, KNOWLEDGE_BASE)

        print("\n✅ Pinecone RAG ready!")
        print("Filter by source? (hr_policy / tech_stack / benefits / compensation / blank for all)")

        while True:
            question = input("\nYou: ").strip()
            if not question:
                continue
            if question.lower() == "quit":
                break

            source_filter = input("Filter source (press Enter to skip): ").strip() or None
            result = pinecone_rag(index, question, source_filter)

            print(f"\n🤖 Answer: {result['answer']}")
            print(f"📚 Sources: {result['sources']}")
            print(f"🎯 Top similarity score: {result['top_score']:.3f}")

    elif choice == "6":
        embeddings_visual_demo()
        input("\n⏎ Press Enter to continue...")

        compare_search_methods()
        input("\n⏎ Press Enter to continue...")

        index = setup_pinecone()
        upsert_documents(index, KNOWLEDGE_BASE)
        input("\n⏎ Press Enter to continue...")

        metadata_filtering_demo(index)
        input("\n⏎ Press Enter to continue...")

        print("\n✅ All lessons complete! Run option 5 to chat with Pinecone RAG")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()