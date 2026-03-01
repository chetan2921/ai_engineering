from graph import run_graph, compiled_graph


TEST_TASKS = [
    {
        "label": "Pure Math",
        "task": "What is 15% compound interest on $5000 over 3 years?"
    },
    {
        "label": "Research",
        "task": "What is LangGraph and why do AI engineers use it?"
    },
    {
        "label": "Code Task",
        "task": "Write and run Python code to find all prime numbers between 1 and 100"
    },
    {
        "label": "Multi-step",
        "task": "Research what Python frameworks are best for AI backends, then write code showing how to set up a basic FastAPI server with one endpoint"
    }
]


def visualize_graph():
    """Show graph structure in terminal"""
    print("\n📊 GRAPH STRUCTURE:")
    print("="*50)
    print("""
    START
      ↓
    [ROUTER] ──→ route decision
      ↓
    ┌─────────────────────────────────┐
    │  simple  → [SYNTHESIZER]        │
    │  math    → [MATH_SOLVER]        │
    │  code    → [CODER]              │
    │  research → [RESEARCHER]        │
    │  multi   → [PLANNER]            │
    │              ↓                  │
    │           [RESEARCHER]          │
    │              ↓                  │
    │    (coder?) [CODER]             │
    └─────────────────────────────────┘
              ↓
        [SYNTHESIZER]
              ↓
       [QUALITY_CHECKER]
        ↓           ↓
    (fails)      (passes)
        ↓           ↓
    [REVISOR]      END
        ↓
  [QUALITY_CHECKER]
    """)


def main():
    print("="*60)
    print("   LANGGRAPH AGENT WORKFLOW")
    print("="*60)
    print("\n  1. Run test tasks")
    print("  2. Interactive mode")
    print("  3. Show graph structure")
    print("  4. Run single test task")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        for task_data in TEST_TASKS:
            print(f"\n{'='*60}")
            print(f"TASK: {task_data['label']}")
            print(f"{'='*60}")
            print(f"Input: {task_data['task']}\n")

            result = run_graph(task_data["task"])

            print(f"\n{'='*60}")
            print("FINAL ANSWER:")
            print("="*60)
            print(result.get("final_answer", "No answer generated"))

            steps = result.get("tool_results") or []
            print(f"\n[Workflow used {len(steps)} tool calls]")

            cont = input("\n⏎ Press Enter for next task (q to quit): ")
            if cont.lower() == 'q':
                break

    elif choice == "2":
        print("\n✅ LangGraph agent ready. Type your task.\n")
        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                break

            print("\n⏳ Running graph workflow...\n")
            result = run_graph(user_input)

            print(f"\n{'='*60}")
            print("ANSWER:")
            print("="*60)
            print(result.get("final_answer", "No answer generated"))

            steps = result.get("tool_results") or []
            if steps:
                print(f"\n[Used {len(steps)} tool calls through the graph]")

    elif choice == "3":
        visualize_graph()

    elif choice == "4":
        print("\nPick a task:")
        for i, t in enumerate(TEST_TASKS, 1):
            print(f"  {i}. {t['label']}: {t['task'][:60]}...")
        pick = int(input("\nChoice: ")) - 1
        if 0 <= pick < len(TEST_TASKS):
            task = TEST_TASKS[pick]
            print(f"\nRunning: {task['task']}\n")
            result = run_graph(task["task"])
            print(f"\nFINAL ANSWER:\n{result.get('final_answer')}")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
