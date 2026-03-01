import json
import time
from multi_agent_graph import run_multi_agent


DEMO_TASKS = [
    {
        "label": "Research + Analysis",
        "task": "Research the top 3 AI agent frameworks (LangChain, LlamaIndex, AutoGen), compare them on ease of use, features, and community, and recommend which one a Flutter developer transitioning to AI engineering should learn first"
    },
    {
        "label": "Research + Code",
        "task": "Research what the Fibonacci sequence is and its applications, then write and execute Python code to generate the first 30 Fibonacci numbers and find which ones are prime"
    },
    {
        "label": "Pure Code",
        "task": "Write and execute Python code that simulates a simple bank account system with deposit, withdraw, and balance check operations, then run 10 random transactions and print the final balance"
    },
    {
        "label": "Full Pipeline",
        "task": "Research current AI engineering salary trends, then write Python code to calculate the salary growth if someone starts at $80,000 and gets 15% raises for 5 years, showing year by year breakdown"
    }
]


def display_result(result: dict, task: str):
    print("\n" + "="*60)
    print("MULTI-AGENT RESULT")
    print("="*60)

    print(f"\n📊 Execution Stats:")
    print(f"  Iterations: {result['iterations']}")
    print(f"  Critic Approved: {result['approved']}")
    print(f"  Critic Score: {result['critic_score']}/10" if result['critic_score'] else "  Critic Score: N/A")
    print(f"  Research Done: {result['research_done']}")
    print(f"  Code Executed: {result['code_done']}")

    print(f"\n{'='*60}")
    print("FINAL ANSWER:")
    print("="*60)
    print(result['final_answer'])


def main():
    print("="*60)
    print("   MULTI-AGENT SYSTEM")
    print("="*60)
    print("""
    Agent Roles:
    🎯 Orchestrator  — Plans the work
    🔍 Researcher    — Gathers information
    💻 Coder         — Writes and runs code
    🎨 Synthesizer   — Writes the answer
    ⚖️  Critic        — Reviews and approves
    """)

    print("  1. Run demo tasks")
    print("  2. Run single demo task")
    print("  3. Enter your own task")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        for task_data in DEMO_TASKS:
            print(f"\n{'='*60}")
            print(f"TASK: {task_data['label']}")
            print(f"Input: {task_data['task'][:100]}...")
            print("="*60)

            start = time.time()
            result = run_multi_agent(task_data["task"])
            elapsed = time.time() - start

            display_result(result, task_data["task"])
            print(f"\n⏱ Total time: {elapsed:.1f}s")

            cont = input("\n⏎ Press Enter for next task (q to quit): ")
            if cont.lower() == 'q':
                break

    elif choice == "2":
        print("\nPick a task:")
        for i, t in enumerate(DEMO_TASKS, 1):
            print(f"  {i}. {t['label']}")
        pick = int(input("\nChoice: ")) - 1
        if 0 <= pick < len(DEMO_TASKS):
            task_data = DEMO_TASKS[pick]
            start = time.time()
            result = run_multi_agent(task_data["task"])
            elapsed = time.time() - start
            display_result(result, task_data["task"])
            print(f"\n⏱ Time: {elapsed:.1f}s")

    elif choice == "3":
        print("\nEnter your task (press Enter twice when done):")
        lines = []
        while True:
            line = input()
            if line == "":
                break
            lines.append(line)
        task = "\n".join(lines)

        print(f"\n⏳ Running multi-agent system...")
        start = time.time()
        result = run_multi_agent(task)
        elapsed = time.time() - start
        display_result(result, task)
        print(f"\n⏱ Time: {elapsed:.1f}s")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
