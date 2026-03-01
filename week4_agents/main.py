import json
from agent import AgentWithMemory


# ============================================
# TEST TASKS
# These are designed to force the agent to
# use multiple tools and reason through steps
# ============================================

TEST_TASKS = [
    {
        "label": "Math + Code",
        "task": "Calculate the compound interest on $10,000 at 8% annual rate for 5 years, then write Python code to plot how the value grows each year and show the final values"
    },
    {
        "label": "Research + Analysis",
        "task": "Search for information about LangChain framework, then summarize the key features and tell me what type of developers should learn it"
    },
    {
        "label": "Multi-step reasoning",
        "task": "What is today's date? How many days until December 31st? What day of the week will that be? Calculate this precisely."
    },
    {
        "label": "Code generation",
        "task": "Write and execute Python code that generates the first 20 Fibonacci numbers, then finds which ones are also prime numbers"
    },
    {
        "label": "Real research task",
        "task": "Search for the latest information about AI agent frameworks in 2024, compare at least 2 of them, and tell me which one a beginner should start with"
    }
]


def run_single_task(agent: AgentWithMemory, task: str, label: str = ""):
    print(f"\n{'='*60}")
    if label:
        print(f"TASK: {label}")
    print(f"{'='*60}")
    print(f"\n📝 {task}\n")
    print("-"*60)

    result = agent.chat(task)

    print("\n" + "="*60)
    print("FINAL ANSWER:")
    print("="*60)
    print(result["answer"])

    if result["tools_used"]:
        print(f"\n🔧 Tools used ({result['steps_taken']} steps):")
        for t in result["tools_used"]:
            print(f"  → {t['tool']}: {t['input'][:80]}...")


def interactive_mode(agent: AgentWithMemory):
    print("\n" + "="*60)
    print("   INTERACTIVE AGENT")
    print("="*60)
    print("Ask anything. The agent will use tools automatically.")
    print("Commands: 'tools' to see available tools, 'quit' to exit\n")

    session_id = "interactive"

    while True:
        user_input = input("\nYou: ").strip()
        if not user_input:
            continue

        if user_input.lower() == "quit":
            break

        if user_input.lower() == "tools":
            from tools import ALL_TOOLS
            print("\n🔧 Available tools:")
            for t in ALL_TOOLS:
                print(f"  • {t.name}: {t.description[:80]}...")
            continue

        print("\n⏳ Agent thinking...\n")
        result = agent.chat(user_input, session_id)

        print("\n" + "="*60)
        print("ANSWER:")
        print(result["answer"])
        print(f"\n[Used {result['steps_taken']} tool calls]")


def main():
    print("="*60)
    print("   AI AGENT WITH TOOLS")
    print("="*60)
    print("\n  1. Run test tasks (watch agent reason)")
    print("  2. Run single test task")
    print("  3. Interactive mode (chat freely)")

    choice = input("\nChoice: ").strip()

    print("\n⏳ Initializing agent...")
    agent = AgentWithMemory()
    print("✅ Agent ready\n")

    if choice == "1":
        for task_data in TEST_TASKS:
            run_single_task(agent, task_data["task"], task_data["label"])
            cont = input("\n⏎ Press Enter for next task (or 'q' to quit): ")
            if cont.lower() == 'q':
                break

    elif choice == "2":
        print("\nPick a task:")
        for i, t in enumerate(TEST_TASKS, 1):
            print(f"  {i}. {t['label']}")
        pick = int(input("\nChoice: ")) - 1
        if 0 <= pick < len(TEST_TASKS):
            task = TEST_TASKS[pick]
            run_single_task(agent, task["task"], task["label"])

    elif choice == "3":
        interactive_mode(agent)

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
