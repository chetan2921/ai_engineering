from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage
from nodes import (
    AgentState,
    router_node,
    planner_node,
    researcher_node,
    coder_node,
    math_node,
    synthesizer_node,
    quality_checker_node,
    revisor_node
)


# ============================================
# ROUTING FUNCTIONS
# These are the decision points in the graph.
# They read state and return the next node name.
# ============================================

def route_after_router(state: AgentState) -> str:
    """Decide which workflow to run based on router decision"""
    plan = state.get("plan", "simple")

    routing = {
        "research": "researcher",
        "code": "coder",
        "math": "math_solver",
        "simple": "synthesizer",
        "multi_step": "planner"
    }
    return routing.get(plan, "synthesizer")


def route_after_planner(state: AgentState) -> str:
    """After planning, start with research"""
    return "researcher"


def route_after_researcher(state: AgentState) -> str:
    """After research, check if we need to code too"""
    subtasks = state.get("subtasks") or []
    current = state.get("current_subtask") or 0

    if current < len(subtasks):
        # Check if next subtask is code-related
        next_task = subtasks[current].lower()
        if any(word in next_task for word in ["code", "write", "execute", "calculate", "compute", "plot"]):
            return "coder"
        elif current < len(subtasks) - 1:
            return "researcher"

    return "synthesizer"


def route_after_quality(state: AgentState) -> str:
    """Decide if answer needs revision or is ready"""
    if state.get("needs_revision"):
        return "revisor"
    return END


def route_after_revisor(state: AgentState) -> str:
    """After revision, check quality again"""
    return "quality_checker"


# ============================================
# BUILD THE GRAPH
# Nodes = what to do
# Edges = when to do it
# Conditional edges = decisions
# ============================================

def build_graph():
    graph = StateGraph(AgentState)

    # Add all nodes
    graph.add_node("router", router_node)
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("coder", coder_node)
    graph.add_node("math_solver", math_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("quality_checker", quality_checker_node)
    graph.add_node("revisor", revisor_node)

    # Entry point
    graph.set_entry_point("router")

    # Router decides which path to take
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "planner": "planner",
            "researcher": "researcher",
            "coder": "coder",
            "math_solver": "math_solver",
            "synthesizer": "synthesizer"
        }
    )

    # Planner → always goes to researcher first
    graph.add_edge("planner", "researcher")

    # Researcher → may go to coder or synthesizer
    graph.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {
            "coder": "coder",
            "researcher": "researcher",
            "synthesizer": "synthesizer"
        }
    )

    # Coder → synthesizer
    graph.add_edge("coder", "synthesizer")

    # Math → synthesizer
    graph.add_edge("math_solver", "synthesizer")

    # Synthesizer → quality check
    graph.add_edge("synthesizer", "quality_checker")

    # Quality check → revision loop or END
    graph.add_conditional_edges(
        "quality_checker",
        route_after_quality,
        {
            "revisor": "revisor",
            END: END
        }
    )

    # Revisor → check quality again
    graph.add_edge("revisor", "quality_checker")

    return graph.compile()


# Compile once, reuse everywhere
compiled_graph = build_graph()


def run_graph(user_input: str) -> dict:
    """Run the full agent graph for a user input"""
    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "user_input": user_input,
        "plan": None,
        "subtasks": None,
        "current_subtask": None,
        "tool_results": [],
        "research_data": None,
        "code_output": None,
        "final_answer": None,
        "needs_revision": None,
        "revision_feedback": None,
        "iteration_count": 0
    }

    result = compiled_graph.invoke(initial_state)
    return result
