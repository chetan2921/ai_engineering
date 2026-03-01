import subprocess
import tempfile
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import config

llm = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0
)

llm_creative = ChatGroq(
    api_key=config.GROQ_API_KEY,
    model="llama-3.3-70b-versatile",
    temperature=0.3
)


def execute_code(code: str) -> dict:
    """Execute Python code safely and return output"""
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', suffix='.py', delete=False
        ) as f:
            f.write(code)
            temp_path = f.name

        result = subprocess.run(
            ["python3", temp_path],
            capture_output=True,
            text=True,
            timeout=15
        )
        os.unlink(temp_path)

        return {
            "success": result.returncode == 0,
            "output": result.stdout,
            "error": result.stderr
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "output": "", "error": "Timeout: code took too long"}
    except Exception as e:
        return {"success": False, "output": "", "error": str(e)}


def fix_code(code: str, error: str, task: str) -> str:
    """Automatically fix code errors"""
    fix_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert Python debugger. Fix the code error. Return ONLY the fixed code."),
        ("human", """Task: {task}

Code with error:
{code}

Error message:
{error}

Fixed code:""")
    ])
    chain = fix_prompt | llm | StrOutputParser()
    fixed = chain.invoke({"task": task, "code": code, "error": error})
    return fixed.strip().strip("```python").strip("```").strip()


def coder_agent(task: str, research_context: str = "", max_retries: int = 3) -> dict:
    """
    Specialized coding agent.
    Writes code, executes it, auto-fixes errors,
    retries up to max_retries times.
    """
    print("\n[CODER] Starting code generation...")

    # Step 1 — Write code
    code_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert Python developer.
        Write clean, well-commented, executable Python code.
        
        Rules:
        - Always print results with descriptive labels
        - Handle errors gracefully  
        - Use only stdlib: math, json, datetime, collections,
          itertools, random, statistics, string, re
        - Return ONLY the code, no markdown fences
        - Make output informative and well formatted
        """),
        ("human", """Task: {task}
        
Research context to use:
{context}

Write complete Python code:""")
    ])

    chain = code_prompt | llm_creative | StrOutputParser()
    code = chain.invoke({
        "task": task,
        "context": research_context or "No context provided."
    })

    # Clean code
    code = code.strip()
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0].strip()
    elif "```" in code:
        code = code.split("```")[1].split("```")[0].strip()

    print(f"[CODER] Generated {len(code.splitlines())} lines")

    # Step 2 — Execute with auto-retry
    attempts = []
    final_output = None
    success = False

    for attempt in range(max_retries):
        print(f"[CODER] Execution attempt {attempt + 1}/{max_retries}")
        result = execute_code(code)

        attempts.append({
            "attempt": attempt + 1,
            "code": code,
            "result": result
        })

        if result["success"] and result["output"]:
            print(f"[CODER] ✅ Success on attempt {attempt + 1}")
            final_output = result["output"]
            success = True
            break
        else:
            error = result["error"] or "No output produced"
            print(f"[CODER] ❌ Failed: {error[:100]}")
            if attempt < max_retries - 1:
                print(f"[CODER] Auto-fixing...")
                code = fix_code(code, error, task)

    return {
        "agent": "coder",
        "task": task,
        "final_code": code,
        "output": final_output or "Code execution failed after all retries",
        "success": success,
        "attempts": len(attempts),
        "execution_history": attempts
    }
