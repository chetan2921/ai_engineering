from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
import config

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


class WorkPlan(BaseModel):
    needs_research: bool = Field(description="Does this task need web research?")
    needs_code: bool = Field(description="Does this task need code execution?")
    research_tasks: List[str] = Field(description="Specific research subtasks")
    code_tasks: List[str] = Field(description="Specific coding subtasks")
    complexity: str = Field(description="low/medium/high")
    expected_output_format: str = Field(description="What the final answer should look like")


def orchestrator_plan(task: str) -> dict:
    """Create a detailed work plan for the other agents"""
    print("\n[ORCHESTRATOR] Creating work plan...")

    parser = JsonOutputParser(pydantic_object=WorkPlan)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an AI project manager.
        Analyze the task and create a detailed execution plan.
        Determine exactly what research and code work is needed.
        Return JSON only.
        {format_instructions}"""),
        ("human", "Task: {task}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    plan = chain.invoke({"task": task})

    print(f"[ORCHESTRATOR] Plan: research={plan['needs_research']}, code={plan['needs_code']}")
    print(f"[ORCHESTRATOR] Complexity: {plan['complexity']}")

    return {"plan": plan}


def orchestrator_synthesize(
    task: str,
    plan: dict,
    research_result: dict,
    code_result: dict,
    critique: dict,
    iteration: int
) -> str:
    """Synthesize all agent outputs into a final answer"""
    print(f"\n[ORCHESTRATOR] Synthesizing (iteration {iteration})...")

    context_parts = []

    if research_result:
        context_parts.append(
            f"## Research Findings\n{research_result.get('report', '')}"
        )

    if code_result and code_result.get("success"):
        context_parts.append(
            f"## Code Execution Results\n```\n{code_result.get('output', '')}\n```"
        )

    if critique and iteration > 1:
        c = critique.get("critique", {})
        feedback = c.get("specific_improvements", [])
        if feedback:
            context_parts.append(
                f"## Required Improvements\n" + "\n".join(f"- {f}" for f in feedback)
            )

    context = "\n\n".join(context_parts)

    synthesize_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a senior AI engineer writing a final comprehensive answer.
        
        Use all the gathered information to write the best possible response.
        
        Requirements:
        - Directly and completely answer the original task
        - Include specific data, numbers, and examples from research
        - Include code results where relevant
        - Structure with clear sections using markdown
        - Be thorough — this is a professional deliverable
        - Address any critique feedback from previous iterations
        
        Expected format: {format}
        """),
        ("human", """Original task: {task}
        
All gathered information:
{context}

Write the final comprehensive answer:""")
    ])

    chain = synthesize_prompt | llm_creative | StrOutputParser()
    answer = chain.invoke({
        "task": task,
        "context": context,
        "format": plan.get("expected_output_format", "Clear, structured markdown response")
    })

    print(f"[ORCHESTRATOR] Synthesis complete: {len(answer)} chars")
    return answer
