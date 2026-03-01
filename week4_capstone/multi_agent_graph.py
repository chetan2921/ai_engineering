from typing import TypedDict, Annotated, Optional
from langgraph.graph import StateGraph, END, add_messages
from langchain_core.messages import HumanMessage, AIMessage

from agents.orchestrator_agent import orchestrator_plan, orchestrator_synthesize
from agents.researcher_agent import researcher_agent
from agents.coder_agent import coder_agent
from agents.critic_agent import critic_agent


# ── Shared State ──────────────────────────────

class MultiAgentState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str

    # Orchestrator
    work_plan: Optional[dict]

    # Agent outputs
    research_result: Optional[dict]
    code_result: Optional[dict]
    critique_result: Optional[dict]

    # Answer evolution
    current_answer: Optional[str]
    final_answer: Optional[str]

    # Control
    iteration: int
    max_iterations: int
    approved: bool


# ── Graph Nodes ───────────────────────────────

def orchestrator_node(state: MultiAgentState) -> MultiAgentState:
    plan_result = orchestrator_plan(state["task"])
    return {
        **state,
        "work_plan": plan_result["plan"],
        "iteration": 0
    }


def research_node(state: MultiAgentState) -> MultiAgentState:
    plan = state["work_plan"]
    research_tasks = plan.get("research_tasks", [state["task"]])
    primary_task = research_tasks[0] if research_tasks else state["task"]

    result = researcher_agent(primary_task)

    # If multiple research tasks, do them all
    if len(research_tasks) > 1:
        for extra_task in research_tasks[1:]:
            extra = researcher_agent(
                extra_task,
                context=result["report"]
            )
            result["report"] += f"\n\n---\n\n{extra['report']}"

    return {**state, "research_result": result}


def code_node(state: MultiAgentState) -> MultiAgentState:
    plan = state["work_plan"]
    code_tasks = plan.get("code_tasks", [])
    research_context = ""

    if state.get("research_result"):
        research_context = state["research_result"].get("report", "")

    primary_task = code_tasks[0] if code_tasks else state["task"]
    result = coder_agent(primary_task, research_context)
    return {**state, "code_result": result}


def synthesizer_node(state: MultiAgentState) -> MultiAgentState:
    answer = orchestrator_synthesize(
        task=state["task"],
        plan=state["work_plan"],
        research_result=state.get("research_result"),
        code_result=state.get("code_result"),
        critique=state.get("critique_result"),
        iteration=state["iteration"] + 1
    )

    return {
        **state,
        "current_answer": answer,
        "iteration": state["iteration"] + 1
    }


def critic_node(state: MultiAgentState) -> MultiAgentState:
    result = critic_agent(
        original_task=state["task"],
        research_report=state.get("research_result", {}).get("report", "") if state.get("research_result") else "",
        code_output=state.get("code_result", {}).get("output", "") if state.get("code_result") else "",
        current_answer=state.get("current_answer", "")
    )

    approved = result["verdict"] == "APPROVE"

    return {
        **state,
        "critique_result": result,
        "approved": approved,
        "final_answer": state["current_answer"] if approved else state.get("final_answer")
    }


# ── Routing Functions ─────────────────────────

def route_after_orchestrator(state: MultiAgentState) -> str:
    plan = state["work_plan"]
    if plan.get("needs_research"):
        return "researcher"
    elif plan.get("needs_code"):
        return "coder"
    return "synthesizer"


def route_after_research(state: MultiAgentState) -> str:
    plan = state["work_plan"]
    if plan.get("needs_code"):
        return "coder"
    return "synthesizer"


def route_after_critic(state: MultiAgentState) -> str:
    if state.get("approved"):
        return END

    if state.get("iteration", 0) >= state.get("max_iterations", 2):
        print("[GRAPH] Max iterations reached. Using best answer.")
        return END

    print(f"[GRAPH] Critic rejected. Revision {state['iteration']}/{state['max_iterations']}")
    return "synthesizer"


# ── Build Graph ───────────────────────────────

def build_multi_agent_graph():
    graph = StateGraph(MultiAgentState)

    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("researcher", research_node)
    graph.add_node("coder", code_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("critic", critic_node)

    graph.set_entry_point("orchestrator")

    graph.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "researcher": "researcher",
            "coder": "coder",
            "synthesizer": "synthesizer"
        }
    )

    graph.add_conditional_edges(
        "researcher",
        route_after_research,
        {
            "coder": "coder",
            "synthesizer": "synthesizer"
        }
    )

    graph.add_edge("coder", "synthesizer")
    graph.add_edge("synthesizer", "critic")

    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "synthesizer": "synthesizer",
            END: END
        }
    )

    return graph.compile()


multi_agent_graph = build_multi_agent_graph()


def run_multi_agent(task: str, max_iterations: int = 2) -> dict:
    initial_state = {
        "messages": [HumanMessage(content=task)],
        "task": task,
        "work_plan": None,
        "research_result": None,
        "code_result": None,
        "critique_result": None,
        "current_answer": None,
        "final_answer": None,
        "iteration": 0,
        "max_iterations": max_iterations,
        "approved": False
    }

    result = multi_agent_graph.invoke(initial_state)

    return {
        "final_answer": result.get("final_answer") or result.get("current_answer"),
        "iterations": result.get("iteration", 0),
        "approved": result.get("approved", False),
        "critic_score": result.get("critique_result", {}).get("score") if result.get("critique_result") else None,
        "research_done": result.get("research_result") is not None,
        "code_done": result.get("code_result") is not None
    }
