import os
import json
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.runnables import RunnablePassthrough

from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0.3
)

llm_precise = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ============================================
# EMBEDDINGS SETUP
# HuggingFace embeddings = completely free
# No API key needed, runs locally
# This converts text → vectors
# ============================================

print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
print("✅ Embedding model ready\n")


# ============================================
# SAMPLE DOCUMENTS
# We'll use these if you don't have PDFs
# This is a fake "company knowledge base"
# ============================================

SAMPLE_DOCS = {
    "company_policy.txt": """
FLOWLY COMPANY POLICY DOCUMENT — 2024

LEAVE POLICY
Annual Leave: All full-time employees receive 24 days of paid annual leave per year.
Sick Leave: 12 days of paid sick leave per year. Doctor's certificate required for 3+ consecutive days.
Maternity Leave: 26 weeks fully paid maternity leave.
Paternity Leave: 2 weeks fully paid paternity leave.
Leave Encashment: Unused leave can be encashed at year end, maximum 10 days.

WORK FROM HOME POLICY
Employees can work from home up to 3 days per week.
Core hours are 10am-4pm IST — all employees must be online during this time.
WFH equipment allowance: Rs 15,000 one-time setup allowance for new joiners.
Internet allowance: Rs 1,000/month reimbursement.

COMPENSATION AND BENEFITS
Health Insurance: Rs 5 lakh family floater for employee, spouse, and 2 children.
Term Life Insurance: 3x annual CTC coverage.
Performance Bonus: Up to 20% of annual CTC based on performance rating.
Annual Increment: Appraisals happen in April, average increment is 12-15%.
Referral Bonus: Rs 50,000 for successful referrals who complete 6 months.

EXPENSE REIMBURSEMENT
Travel: Economy class for domestic, business class for international flights over 6 hours.
Meals during travel: Rs 2,000/day domestic, $50/day international.
Claims must be submitted within 30 days with receipts.

CODE OF CONDUCT
Employees must maintain confidentiality of company information.
Conflicts of interest must be disclosed to HR immediately.
Zero tolerance policy for harassment of any kind.
Violation of code of conduct can result in immediate termination.
""",

    "product_manual.txt": """
FLOWLY PRODUCT MANUAL — Version 3.2

GETTING STARTED
Creating an account: Visit app.flowly.com and click Sign Up. 
Verification email will arrive within 2 minutes.
Free plan includes 5 projects and 3 team members.

PROJECTS
Creating a project: Dashboard → New Project → Enter name and description.
Project templates available: Software Development, Marketing Campaign, Event Planning, Product Launch.
Archive a project: Project Settings → Archive. Archived projects don't count toward your limit.

TASKS
Creating tasks: Click + in any project or press 'T' shortcut.
Task properties: Title, Description, Assignee, Due Date, Priority (Low/Medium/High/Urgent), Labels.
Subtasks: Any task can have unlimited subtasks.
Task dependencies: Link tasks as blockers in the task detail view.
Recurring tasks: Set in task settings — daily, weekly, monthly, or custom.

COLLABORATION
Comments: Tag teammates with @username in any task comment.
File attachments: Up to 100MB per file, 10GB storage on Pro plan.
Activity log: Full history of all changes to a task or project.

INTEGRATIONS
Slack: Connect in Settings → Integrations → Slack. Get notifications in any channel.
GitHub: Link PRs and commits directly to tasks.
Google Drive: Attach Drive files directly in tasks.
Zapier: 500+ automation possibilities with other tools.

BILLING
Upgrade to Pro: Settings → Billing → Upgrade.
Pro plan: $12/month per user billed monthly, $9/month billed annually.
Enterprise: Custom pricing, contact sales@flowly.com
Cancellation: Cancel anytime, access until end of billing period.
Refund policy: 14-day money-back guarantee, no questions asked.

KEYBOARD SHORTCUTS
T — New task
P — New project  
/ — Search
G then D — Go to Dashboard
G then I — Go to Inbox
? — Show all shortcuts
""",

    "technical_docs.txt": """
FLOWLY API DOCUMENTATION — v2.0

AUTHENTICATION
All API requests require Bearer token authentication.
Get your API key from Settings → Developer → API Keys.
Rate limit: 1000 requests/hour on Pro, 100/hour on Free.

BASE URL
https://api.flowly.com/v2

ENDPOINTS

GET /projects
Returns all projects for authenticated user.
Query params: status (active/archived), limit (default 20, max 100)
Response: { projects: [...], total: number, page: number }

POST /projects
Create a new project.
Body: { name: string, description?: string, template?: string }
Returns: created project object

GET /tasks
Get tasks across all projects or for a specific project.
Query params: project_id, assignee, status, due_before, due_after
Response: { tasks: [...], total: number }

POST /tasks
Create a task.
Body: { title, project_id, assignee_id?, due_date?, priority? }

PUT /tasks/:id
Update a task. Body: any task fields to update.

WEBHOOKS
Register webhooks at Settings → Developer → Webhooks.
Events: task.created, task.updated, task.completed, project.created
Payload includes full object and event metadata.

ERROR CODES
400 — Bad request, check request body
401 — Invalid or expired API key
403 — Insufficient permissions
404 — Resource not found
429 — Rate limit exceeded, retry after header included
500 — Server error, contact support
"""
}


# ============================================
# STEP 1 — DOCUMENT LOADING
# Load from different sources
# ============================================

def load_from_text_files(docs_dict: dict) -> list:
    """Create temp files and load them"""
    all_docs = []
    for filename, content in docs_dict.items():
        with open(filename, "w") as f:
            f.write(content)
        loader = TextLoader(filename)
        docs = loader.load()
        # Add source metadata — crucial for citations
        for doc in docs:
            doc.metadata["source"] = filename
            doc.metadata["type"] = "text"
        all_docs.extend(docs)
        os.remove(filename)  # Clean up temp files
    print(f"✅ Loaded {len(all_docs)} documents")
    return all_docs


def load_from_pdf(pdf_path: str) -> list:
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    for doc in docs:
        doc.metadata["type"] = "pdf"
    print(f"✅ Loaded PDF: {len(docs)} pages")
    return docs


def load_from_url(url: str) -> list:
    loader = WebBaseLoader(url)
    docs = loader.load()
    for doc in docs:
        doc.metadata["type"] = "web"
        doc.metadata["source"] = url
    print(f"✅ Loaded URL: {url}")
    return docs


# ============================================
# STEP 2 — CHUNKING
# Split docs into chunks the LLM can handle
# Chunk size and overlap matter a LOT
# ============================================

def chunk_documents(docs: list, chunk_size=800, chunk_overlap=150) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]  # Split priority order
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks from {len(docs)} documents")
    print(f"   Avg chunk size: {sum(len(c.page_content) for c in chunks) // len(chunks)} chars")
    return chunks


# ============================================
# STEP 3 — VECTOR STORE
# Store chunks as vectors in ChromaDB
# Persist to disk so you don't re-embed every time
# ============================================

def create_vectorstore(chunks: list, persist_dir="./faiss_db") -> FAISS:
    print(f"⏳ Creating embeddings and storing in FAISS...")
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    vectorstore.save_local(persist_dir)
    print(f"✅ Vectorstore created with {vectorstore.index.ntotal} chunks")
    return vectorstore


def load_vectorstore(persist_dir="./faiss_db") -> FAISS:
    """Load existing vectorstore — no re-embedding needed"""
    vectorstore = FAISS.load_local(
        folder_path=persist_dir,
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
    count = vectorstore.index.ntotal
    print(f"✅ Loaded existing vectorstore ({count} chunks)")
    return vectorstore


# ============================================
# STEP 4 — RETRIEVAL
# Find the most relevant chunks for a query
# k=4 means retrieve top 4 most similar chunks
# ============================================

def get_retriever(vectorstore: FAISS, k=4):
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )


def retrieve_with_scores(vectorstore: FAISS, query: str, k=4):
    """Show similarity scores — great for debugging"""
    results = vectorstore.similarity_search_with_score(query, k=k)
    print(f"\n🔍 Retrieved {len(results)} chunks for: '{query}'")
    for i, (doc, score) in enumerate(results, 1):
        source = doc.metadata.get("source", "unknown")
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"   {i}. Score: {score:.3f} | Source: {source}")
        print(f"      Preview: {preview}...")
    return [doc for doc, _ in results]


# ============================================
# STEP 5 — GENERATION
# Use retrieved chunks as context
# This is the RAG magic
# ============================================

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
- Answer ONLY from the context provided
- If the answer is not in the context, say "I don't have information about that in my knowledge base"
- Always cite which document your answer comes from
- Be concise and accurate
- If asked about something partially covered, answer what you can and note what's missing

Context:
{context}"""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])


def format_context(docs: list) -> str:
    """Format retrieved docs into a clean context string"""
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        formatted.append(f"[Source {i} — {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def rag_answer(
    question: str,
    vectorstore: FAISS,
    history: list = [],
    show_sources: bool = True
) -> dict:

    # Retrieve relevant chunks
    retriever = get_retriever(vectorstore)
    relevant_docs = retriever.invoke(question)
    context = format_context(relevant_docs)

    # Generate answer
    chain = RAG_PROMPT | llm | StrOutputParser()
    answer = chain.invoke({
        "context": context,
        "history": history,
        "question": question
    })

    sources = list(set([
        doc.metadata.get("source", "unknown")
        for doc in relevant_docs
    ]))

    return {
        "answer": answer,
        "sources": sources,
        "chunks_used": len(relevant_docs)
    }


# ============================================
# FULL RAG CHATBOT
# Combines RAG + Memory — the real deal
# ============================================

class RAGChatbot:
    def __init__(self, vectorstore: FAISS, name="DocBot"):
        self.vectorstore = vectorstore
        self.name = name
        self.history = []
        self.query_count = 0

    def chat(self, question: str, show_sources=True) -> str:
        self.query_count += 1

        result = rag_answer(
            question=question,
            vectorstore=self.vectorstore,
            history=self.history,
            show_sources=show_sources
        )

        # Update history
        self.history.append(HumanMessage(content=question))
        self.history.append(AIMessage(content=result["answer"]))

        # Keep history manageable
        if len(self.history) > 10:
            self.history = self.history[-10:]

        if show_sources:
            sources_text = f"\n\n📚 Sources: {', '.join(result['sources'])}"
            return result["answer"] + sources_text

        return result["answer"]

    def debug_retrieval(self, question: str):
        """Show exactly what chunks are being retrieved"""
        print(f"\n🔍 DEBUG — Retrieving for: '{question}'")
        retrieve_with_scores(self.vectorstore, question)


# ============================================
# Main App
# ============================================

def setup_knowledge_base(force_rebuild=False):
    db_path = "./faiss_db"

    if Path(db_path).exists() and not force_rebuild:
        print("📂 Found existing knowledge base")
        return load_vectorstore(db_path)

    print("🔨 Building knowledge base from scratch...")
    docs = load_from_text_files(SAMPLE_DOCS)
    chunks = chunk_documents(docs)
    vectorstore = create_vectorstore(chunks, db_path)
    return vectorstore


def main():
    print("=" * 60)
    print("   FLOWLY RAG KNOWLEDGE BASE")
    print("=" * 60)

    print("\n  1. Chat with knowledge base (Q&A)")
    print("  2. Debug mode (see retrieved chunks)")
    print("  3. Load your own PDF and chat with it")
    print("  4. Rebuild knowledge base")
    print("  5. Load a URL and chat with it")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        vectorstore = setup_knowledge_base()
        bot = RAGChatbot(vectorstore)

        print("\n✅ Knowledge base ready!")
        print("Ask anything about Flowly policies, product, or API")
        print("Type 'debug' before your question to see retrieved chunks")
        print("Type 'quit' to exit\n")

        while True:
            question = input("You: ").strip()
            if not question:
                continue
            if question.lower() == "quit":
                break

            debug = False
            if question.lower().startswith("debug "):
                debug = True
                question = question[6:]
                bot.debug_retrieval(question)

            answer = bot.chat(question)
            print(f"\n{bot.name}: {answer}\n")

    elif choice == "2":
        vectorstore = setup_knowledge_base()

        print("\nEnter a question to see exactly what chunks get retrieved:")
        question = input("Question: ").strip()
        docs = retrieve_with_scores(vectorstore, question)

        print("\n📄 Full chunk content:")
        for i, doc in enumerate(docs, 1):
            print(f"\n--- Chunk {i} ---")
            print(doc.page_content)

    elif choice == "3":
        pdf_path = input("\nPDF path: ").strip()
        if not Path(pdf_path).exists():
            print("❌ File not found")
            return

        print("\n⏳ Processing PDF...")
        docs = load_from_pdf(pdf_path)
        chunks = chunk_documents(docs)
        vectorstore = create_vectorstore(chunks, "./pdf_db")
        bot = RAGChatbot(vectorstore, name="PDFBot")

        print(f"\n✅ Ready! Ask questions about your PDF\n")

        while True:
            question = input("You: ").strip()
            if not question:
                continue
            if question.lower() == "quit":
                break
            answer = bot.chat(question)
            print(f"\nPDFBot: {answer}\n")

    elif choice == "4":
        import shutil
        if Path("./faiss_db").exists():
            shutil.rmtree("./faiss_db")
        vectorstore = setup_knowledge_base(force_rebuild=True)
        print("✅ Knowledge base rebuilt successfully")

    elif choice == "5":
        url = input("\nEnter URL: ").strip()
        print(f"\n⏳ Loading {url}...")

        try:
            docs = load_from_url(url)
            chunks = chunk_documents(docs)
            vectorstore = create_vectorstore(chunks, "./url_db")
            bot = RAGChatbot(vectorstore, name="WebBot")

            print(f"\n✅ Ready! Ask questions about the webpage\n")

            while True:
                question = input("You: ").strip()
                if not question:
                    continue
                if question.lower() == "quit":
                    break
                answer = bot.chat(question)
                print(f"\nWebBot: {answer}\n")
        except Exception as e:
            print(f"❌ Failed to load URL: {e}")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()