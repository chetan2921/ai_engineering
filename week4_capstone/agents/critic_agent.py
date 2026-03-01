from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
import config

llm = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0
)


class CritiqueResult(BaseModel):
    overall_score: int = Field(description="Score 1-10")
    accuracy_score: int = Field(description="Accuracy score 1-10")
    completeness_score: int = Field(description="Completeness score 1-10")
    clarity_score: int = Field(description="Clarity score 1-10")
    strengths: List[str] = Field(description="What the answer does well")
    weaknesses: List[str] = Field(description="What the answer does poorly")
    missing_elements: List[str] = Field(description="What's missing from the answer")
    specific_improvements: List[str] = Field(description="Exact things to improve")
    verdict: str = Field(description="APPROVE or REVISE")
    revision_priority: str = Field(description="high/medium/low if REVISE")


def critic_agent(
    original_task: str,
    research_report: str,
    code_output: str,
    current_answer: str
) -> dict:
    """
    Specialized critic agent.
    Reviews all work products and gives detailed feedback.
    Acts as a senior engineer doing a code/work review.
    """
    print("\n[CRITIC] Reviewing all outputs...")

    parser = JsonOutputParser(pydantic_object=CritiqueResult)

    critique_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a senior AI engineer and technical reviewer.
        Your job is to critically evaluate the quality of work done.
        Be constructive but honest. Don't approve mediocre work.
        
        Scoring guide:
        9-10: Excellent, publish-ready
        7-8: Good, minor improvements needed
        5-6: Acceptable but needs work
        3-4: Poor, significant issues
        1-2: Fails to address the task
        
        {format_instructions}"""),
        ("human", """
ORIGINAL TASK:
{task}

RESEARCH CONDUCTED:
{research}

CODE OUTPUT:
{code_output}

CURRENT ANSWER TO REVIEW:
{answer}

Evaluate this work thoroughly:""")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = critique_prompt | llm | parser
    result = chain.invoke({
        "task": original_task,
        "research": research_report or "No research conducted",
        "code_output": code_output or "No code executed",
        "answer": current_answer
    })

    print(f"[CRITIC] Score: {result['overall_score']}/10 | Verdict: {result['verdict']}")
    if result['weaknesses']:
        print(f"[CRITIC] Issues: {result['weaknesses'][:2]}")

    return {
        "agent": "critic",
        "critique": result,
        "score": result["overall_score"],
        "verdict": result["verdict"]
    }
