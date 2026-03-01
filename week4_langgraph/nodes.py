import json
from typing import TypedDict, Annotated, List, Optional
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from langgraph.graph import add_messages
import config
from tools import ALL_TOOLS, web_search, calculator, python_repl


# ============================================
# STATE — The backbone of LangGraph
# Every node reads from AND writes to state.
# State flows through the entire graph.
# Think of it as shared memory for the workflow.
# ============================================

class AgentState(TypedDict):
    # Core
    messages: Annotated[list, add_messages]  # Full conversation
    user_input: str                           # Original user question

    # Planning
    plan: Optional[str]                       # What the agent decided to do
    subtasks: Optional[List[str]]             # Broken down steps
    current_subtask: Optional[int]            # Which step we're on

    # Execution
    tool_results: Optional[List[dict]]        # Results from tool calls
    research_data: Optional[str]              # Gathered information
    code_output: Optional[str]                # Code execution results

    # Output
    final_answer: Optional[str]               # The finished answer
    needs_revision: Optional[bool]            # Does answer need improvement
    revision_feedback: Optional[str]          # Why it needs revision
    iteration_count: Optional[int]            # Loop counter


# ============================================
# LLM SETUP
# ============================================

llm = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0
)

llm_creative = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0.7
)


# ============================================
# NODE 1 — ROUTER
# First node every request hits.
# Decides which workflow path to take.
# This is the traffic controller.
# ============================================

class RouteDecision(BaseModel):
    route: str = Field(description="One of: research, code, math, simple, multi_step")
    reason: str = Field(description="Why this route was chosen")
    complexity: str = Field(description="low/medium/high")


def router_node(state: AgentState) -> AgentState:
    """Analyze the request and decide which workflow path to take"""
    print("\n[ROUTER] Analyzing request...")

    parser = JsonOutputParser(pydantic_object=RouteDecision)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """Analyze the user's request and route it.
        Routes:
        - research: needs web search or factual lookups
        - code: needs code writing or execution
        - math: needs calculations
        - simple: can answer directly from knowledge
        - multi_step: complex task needing research + code + analysis
        
        Return JSON only.
        {format_instructions}"""),
        ("human", "{input}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    result = chain.invoke({"input": state["user_input"]})

    print(f"[ROUTER] Route: {result['route']} | Complexity: {result['complexity']}")
    print(f"[ROUTER] Reason: {result['reason']}")

    return {
        **state,
        "plan": result["route"],
        "messages": state["messages"] + [
            SystemMessage(content=f"Routing to: {result['route']} workflow")
        ]
    }


# ============================================
# NODE 2 — PLANNER
# For complex tasks: break into subtasks
# Only activated for multi_step route
# ============================================

def planner_node(state: AgentState) -> AgentState:
    """Break complex tasks into ordered subtasks"""
    print("\n[PLANNER] Breaking down task...")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a task planner. Break the user's request into 
        3-5 clear, ordered subtasks. Return ONLY a JSON array of strings.
        Each subtask should be actionable and specific.
        Example: ["Search for X", "Calculate Y using results", "Write code to visualize Z"]
        """),
        ("human", "{input}")
    ])

    chain = prompt | llm | StrOutputParser()
    result = chain.invoke({"input": state["user_input"]})

    try:
        result = result.strip().strip("```json").strip("```").strip()
        subtasks = json.loads(result)
    except Exception:
        subtasks = [state["user_input"]]

    print(f"[PLANNER] Subtasks:")
    for i, task in enumerate(subtasks, 1):
        print(f"  {i}. {task}")

    return {
        **state,
        "subtasks": subtasks,
        "current_subtask": 0,
        "tool_results": [],
        "iteration_count": 0
    }


# ============================================
# NODE 3 — RESEARCHER
# Gathers information from web
# ============================================

def researcher_node(state: AgentState) -> AgentState:
    """Search the web for relevant information"""
    print("\n[RESEARCHER] Searching for information...")

    # Determine what to search for
    query = state.get("user_input", "")
    if state.get("subtasks") and state.get("current_subtask") is not None:
        idx = state["current_subtask"]
        if idx < len(state["subtasks"]):
            query = state["subtasks"][idx]

    # Generate optimized search query
    optimize_prompt = ChatPromptTemplate.from_messages([
        ("system", "Convert this task into an optimal web search query. Return ONLY the query, nothing else."),
        ("human", "{task}")
    ])
    chain = optimize_prompt | llm | StrOutputParser()
    search_query = chain.invoke({"task": query}).strip()

    print(f"[RESEARCHER] Searching: '{search_query}'")

    # Execute search
    search_result = web_search.invoke(search_query)

    # Summarize the results
    summarize_prompt = ChatPromptTemplate.from_messages([
        ("system", """Summarize these search results into key facts relevant to the task.
        Be concise. Extract only the most important information.
        Format as bullet points."""),
        ("human", "Task: {task}\n\nSearch Results:\n{results}")
    ])
    chain = summarize_prompt | llm | StrOutputParser()
    summary = chain.invoke({"task": query, "results": search_result})

    print(f"[RESEARCHER] Found information, summarized to {len(summary)} chars")

    tool_results = state.get("tool_results") or []
    tool_results.append({
        "node": "researcher",
        "query": search_query,
        "result": summary
    })

    return {
        **state,
        "research_data": summary,
        "tool_results": tool_results,
        "current_subtask": (state.get("current_subtask") or 0) + 1
    }


# ============================================
# NODE 4 — CODER
# Writes and executes Python code
# ============================================

def coder_node(state: AgentState) -> AgentState:
    """Write and execute Python code to solve the task"""
    print("\n[CODER] Writing code...")

    task = state.get("user_input", "")
    context = state.get("research_data", "")
    if state.get("subtasks") and state.get("current_subtask") is not None:
        idx = state["current_subtask"]
        subtasks = state["subtasks"]
        if idx < len(subtasks):
            task = subtasks[idx]

    code_prompt = ChatPromptTemplate.from_messages([
        ("system", """Write clean, executable Python code to complete the task.
        Rules:
        - Always print results with clear labels
        - Handle edge cases
        - Add brief comments for complex logic
        - Return ONLY the code, no markdown, no explanation
        - No external imports except: math, json, datetime, collections, itertools, random
        """),
        ("human", """Task: {task}
        
Available context:
{context}

Write the Python code:""")
    ])

    chain = code_prompt | llm | StrOutputParser()
    code = chain.invoke({"task": task, "context": context})

    # Clean code
    code = code.strip()
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0].strip()
    elif "```" in code:
        code = code.split("```")[1].split("```")[0].strip()

    print(f"[CODER] Generated {len(code.split(chr(10)))} lines of code")
    print(f"[CODER] Executing...")

    output = python_repl.invoke(code)

    print(f"[CODER] Output: {output[:200]}...")

    tool_results = state.get("tool_results") or []
    tool_results.append({
        "node": "coder",
        "code": code,
        "output": output
    })

    return {
        **state,
        "code_output": output,
        "tool_results": tool_results,
        "current_subtask": (state.get("current_subtask") or 0) + 1
    }


# ============================================
# NODE 5 — MATH SOLVER
# Handles calculations precisely
# ============================================

def math_node(state: AgentState) -> AgentState:
    """Extract and solve mathematical problems"""
    print("\n[MATH] Solving calculation...")

    extract_prompt = ChatPromptTemplate.from_messages([
        ("system", """Extract the mathematical expression from the user's request.
        Convert word problems into Python math expressions.
        Return ONLY the expression, nothing else.
        Examples:
        'compound interest 1000 at 5% for 3 years' → '1000 * (1 + 0.05) ** 3'
        '15% of 250' → '0.15 * 250'
        'sqrt of 144' → 'math.sqrt(144)'
        """),
        ("human", "{input}")
    ])

    chain = extract_prompt | llm | StrOutputParser()
    expression = chain.invoke({"input": state["user_input"]}).strip()

    print(f"[MATH] Expression: {expression}")
    result = calculator.invoke(expression)
    print(f"[MATH] Result: {result}")

    tool_results = state.get("tool_results") or []
    tool_results.append({
        "node": "math",
        "expression": expression,
        "result": result
    })

    return {
        **state,
        "tool_results": tool_results,
        "research_data": f"Calculation: {expression} = {result}"
    }


# ============================================
# NODE 6 — SYNTHESIZER
# Takes all gathered info and writes final answer
# This is where everything comes together
# ============================================

def synthesizer_node(state: AgentState) -> AgentState:
    """Combine all gathered information into a final answer"""
    print("\n[SYNTHESIZER] Writing final answer...")

    # Build context from all tool results
    context_parts = []
    for result in (state.get("tool_results") or []):
        node = result.get("node", "unknown")
        if node == "researcher":
            context_parts.append(f"Research findings:\n{result.get('result', '')}")
        elif node == "coder":
            context_parts.append(f"Code output:\n{result.get('output', '')}")
        elif node == "math":
            context_parts.append(f"Calculation: {result.get('result', '')}")

    context = "\n\n".join(context_parts)

    synthesize_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are writing the final answer to the user.
        Use the gathered information to write a complete, clear response.
        
        Rules:
        - Answer the question directly and completely
        - Include specific numbers/facts from the research
        - Structure the answer well with clear sections if needed
        - Be comprehensive but not verbose
        - If code was executed, include key results
        """),
        ("human", """Original question: {question}
        
Gathered information:
{context}

Write the final comprehensive answer:""")
    ])

    chain = synthesize_prompt | llm_creative | StrOutputParser()
    answer = chain.invoke({
        "question": state["user_input"],
        "context": context if context else "Answer from general knowledge."
    })

    print(f"[SYNTHESIZER] Answer generated ({len(answer)} chars)")
    return {
        **state,
        "final_answer": answer,
        "messages": state["messages"] + [AIMessage(content=answer)]
    }


# ============================================
# NODE 7 — QUALITY CHECKER
# Reviews the answer before sending to user
# Self-correction loop
# ============================================

class QualityCheck(BaseModel):
    passes: bool = Field(description="Does the answer fully address the question?")
    issues: List[str] = Field(description="List of issues if any")
    feedback: str = Field(description="Specific feedback for improvement")


def quality_checker_node(state: AgentState) -> AgentState:
    """Check if the answer is good enough or needs revision"""
    print("\n[QUALITY] Checking answer quality...")

    iteration = state.get("iteration_count") or 0

    # Max 2 revision loops — prevent infinite loops
    if iteration >= 2:
        print("[QUALITY] Max iterations reached, accepting answer")
        return {**state, "needs_revision": False}

    parser = JsonOutputParser(pydantic_object=QualityCheck)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a quality checker for AI responses.
        Check if the answer fully, accurately addresses the question.
        Be strict — the answer must be complete and correct.
        Return JSON only.
        {format_instructions}"""),
        ("human", """Question: {question}
        
Answer to check:
{answer}

Evaluate this answer:""")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    result = chain.invoke({
        "question": state["user_input"],
        "answer": state.get("final_answer", "")
    })

    print(f"[QUALITY] Passes: {result['passes']}")
    if not result["passes"]:
        print(f"[QUALITY] Issues: {result['issues']}")

    return {
        **state,
        "needs_revision": not result["passes"],
        "revision_feedback": result["feedback"],
        "iteration_count": iteration + 1
    }


# ============================================
# NODE 8 — REVISOR
# Improves the answer based on quality feedback
# ============================================

def revisor_node(state: AgentState) -> AgentState:
    """Improve the answer based on quality checker feedback"""
    print("\n[REVISOR] Improving answer...")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are improving an AI response based on feedback. Make it better."),
        ("human", """Original question: {question}

Current answer:
{answer}

Feedback for improvement:
{feedback}

Write an improved answer:""")
    ])

    chain = prompt | llm_creative | StrOutputParser()
    improved = chain.invoke({
        "question": state["user_input"],
        "answer": state.get("final_answer", ""),
        "feedback": state.get("revision_feedback", "")
    })

    print(f"[REVISOR] Answer improved")
    return {
        **state,
        "final_answer": improved,
        "messages": state["messages"] + [AIMessage(content=improved)]
    }
