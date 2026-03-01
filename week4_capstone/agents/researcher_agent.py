import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from duckduckgo_search import DDGS
import config

llm = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0
)


def search_web(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No results found."
        return "\n---\n".join([
            f"Title: {r['title']}\nURL: {r['href']}\nSummary: {r['body']}"
            for r in results
        ])
    except Exception as e:
        return f"Search failed: {e}"


def researcher_agent(task: str, context: str = "") -> dict:
    """
    Specialized research agent.
    Takes a task, generates optimal search queries,
    searches multiple angles, synthesizes findings.
    """
    print("\n[RESEARCHER] Starting research...")

    # Step 1 — Generate multiple search queries
    query_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a research specialist. Generate 3 different search queries
        to thoroughly research this topic. Cover different angles.
        Return ONLY a JSON array of 3 query strings."""),
        ("human", "Research task: {task}")
    ])
    chain = query_prompt | llm | StrOutputParser()
    queries_raw = chain.invoke({"task": task})

    try:
        queries_raw = queries_raw.strip().strip("```json").strip("```").strip()
        queries = json.loads(queries_raw)
    except Exception:
        queries = [task]

    print(f"[RESEARCHER] Generated {len(queries)} search queries")

    # Step 2 — Search all queries
    all_results = []
    for q in queries:
        print(f"[RESEARCHER] Searching: '{q}'")
        result = search_web(q)
        all_results.append(f"Query: {q}\n{result}")

    combined_results = "\n\n===\n\n".join(all_results)

    # Step 3 — Synthesize findings
    synthesize_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a research analyst. Synthesize these search results
        into a comprehensive, well-structured research report.
        
        Structure your report as:
        ## Key Findings
        ## Important Details  
        ## Data and Numbers
        ## Sources and Context
        
        Be thorough. Include specific facts, numbers, and examples.
        This report will be used by other agents to complete a task."""),
        ("human", """Research task: {task}
        
Previous context: {context}

Search results:
{results}

Write the research report:""")
    ])

    chain = synthesize_prompt | llm | StrOutputParser()
    report = chain.invoke({
        "task": task,
        "context": context or "None",
        "results": combined_results
    })

    print(f"[RESEARCHER] Research complete. Report: {len(report)} chars")

    return {
        "agent": "researcher",
        "task": task,
        "queries_used": queries,
        "report": report,
        "raw_results_count": len(all_results)
    }
