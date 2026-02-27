import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# --- Test Problems ---
# These are deliberately tricky — LLMs fail them without CoT

PROBLEMS = {
    "1": {
        "label": "Logic Puzzle",
        "text": """
            5 friends are sitting in a row. 
            Alice is not next to Bob. 
            Charlie is between Alice and David. 
            Eve is at one of the ends. 
            Bob is next to Eve.
            Who is in the middle?
        """
    },
    "2": {
        "label": "Math Word Problem",
        "text": """
            A store sells apples for $1.20 each and oranges for $0.85 each.
            John buys some apples and oranges and pays exactly $10.00.
            He buys more apples than oranges.
            How many of each did he buy?
        """
    },
    "3": {
        "label": "Business Decision",
        "text": """
            A startup has $50,000 left in the bank.
            They're burning $15,000/month.
            They have a deal on the table: 
            - Option A: Take $100k now but give away 30% equity
            - Option B: Wait 2 months for a $200k deal at 15% equity
            The $200k deal has a 70% chance of closing.
            What should they do?
        """
    },
    "4": {
        "label": "Code Bug",
        "text": """
            This Python function is supposed to return the second largest 
            number in a list but it has a bug. Find it and fix it.
            
            def second_largest(nums):
                nums.sort()
                return nums[-2]
                
            It fails on: second_largest([5, 5, 5])
            And on: second_largest([3])
        """
    }
}


# ============================================
# METHOD 1: Vanilla — No reasoning guidance
# ============================================
def vanilla_answer(problem):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Answer the question."
            },
            {
                "role": "user",
                "content": problem
            }
        ],
        temperature=0
    )
    return response.choices[0].message.content


# ============================================
# METHOD 2: Basic CoT — "Think step by step"
# ============================================
def basic_cot_answer(problem):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant. Think step by step before answering."
            },
            {
                "role": "user",
                "content": f"{problem}\n\nThink through this step by step, then give your final answer."
            }
        ],
        temperature=0
    )
    return response.choices[0].message.content


# ============================================
# METHOD 3: Structured CoT — Forced reasoning format
# This is what you'll use in production
# ============================================
def structured_cot_answer(problem):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """You are an expert problem solver. 
                You MUST follow this exact reasoning structure:

                UNDERSTAND: Restate the problem in your own words
                IDENTIFY: List all the key facts and constraints
                PLAN: Describe your approach before executing it
                SOLVE: Work through it step by step, showing all work
                VERIFY: Check your answer makes sense
                ANSWER: State the final answer clearly in one sentence"""
            },
            {
                "role": "user",
                "content": problem
            }
        ],
        temperature=0
    )
    return response.choices[0].message.content


# ============================================
# BONUS: Structured CoT that returns JSON
# Combine yesterday's skill with today's
# ============================================
def structured_cot_json(problem):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """You are an expert problem solver.
                Return ONLY a valid JSON object with this exact structure:
                {
                    "understanding": "restate the problem",
                    "key_facts": ["fact1", "fact2"],
                    "approach": "your plan before solving",
                    "steps": ["step1", "step2", "step3"],
                    "verification": "how you checked the answer",
                    "final_answer": "the answer in one clear sentence",
                    "confidence": "high/medium/low"
                }
                No markdown. No explanation. Just JSON."""
            },
            {
                "role": "user",
                "content": problem
            }
        ],
        temperature=0
    )
    
    raw = response.choices[0].message.content
    cleaned = re.sub(r'```json\s*', '', raw)
    cleaned = re.sub(r'```\s*', '', cleaned).strip()
    
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"error": "Failed to parse", "raw": raw}


# ============================================
# Main App
# ============================================
def display_comparison(problem_text, problem_label):
    print("\n" + "="*60)
    print(f"PROBLEM: {problem_label}")
    print("="*60)
    print(problem_text.strip())
    
    print("\n" + "-"*60)
    print("METHOD 1: VANILLA (No CoT)")
    print("-"*60)
    print(vanilla_answer(problem_text))
    
    print("\n" + "-"*60)
    print("METHOD 2: BASIC CoT (Think step by step)")
    print("-"*60)
    print(basic_cot_answer(problem_text))
    
    print("\n" + "-"*60)
    print("METHOD 3: STRUCTURED CoT (Forced format)")
    print("-"*60)
    print(structured_cot_answer(problem_text))
    
    print("\n" + "-"*60)
    print("BONUS: STRUCTURED CoT → JSON OUTPUT")
    print("-"*60)
    result = structured_cot_json(problem_text)
    print(json.dumps(result, indent=2))


def main():
    print("=" * 60)
    print("   CHAIN-OF-THOUGHT PROBLEM SOLVER")
    print("=" * 60)
    print("\nPick a problem to solve:")
    
    for key, val in PROBLEMS.items():
        print(f"  {key}. {val['label']}")
    print("  5. Run ALL and compare")
    print("  6. Enter your own problem")
    
    choice = input("\nChoice: ").strip()
    
    if choice == "5":
        for key, val in PROBLEMS.items():
            display_comparison(val["text"], val["label"])
            input("\n⏎  Press Enter for next problem...")
    
    elif choice == "6":
        print("\nEnter your problem (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        custom_problem = "\n".join(lines)
        display_comparison(custom_problem, "Custom Problem")
    
    elif choice in PROBLEMS:
        display_comparison(PROBLEMS[choice]["text"], PROBLEMS[choice]["label"])
    
    else:
        print("Invalid choice")
        return
    
    print("\n✅ Done! Check how the quality improves from Method 1 → 3")


if __name__ == "__main__":
    main()
