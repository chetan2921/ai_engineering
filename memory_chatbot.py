import os
import json
from datetime import datetime
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

llm_precise = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0
)


# ============================================
# LESSON 1 — How memory actually works
# There is no magic. Memory = sending the full
# conversation history in every API call.
# That's it. Let's prove it.
# ============================================

def memory_under_the_hood():
    print("\n--- HOW MEMORY ACTUALLY WORKS ---")
    print("Watch what gets sent to the LLM on each turn\n")

    history = []  # This IS the memory — just a list

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "quit":
            break

        # Add user message to history
        history.append(HumanMessage(content=user_input))

        # Build messages — system + full history every single time
        messages = [
            SystemMessage(content="You are a helpful assistant."),
            *history  # Entire conversation, every call
        ]

        # Show what's being sent (this is the learning moment)
        print(f"\n[SENT TO LLM — {len(messages)} messages total]")
        for m in messages:
            role = m.__class__.__name__.replace("Message", "")
            preview = m.content[:60] + "..." if len(m.content) > 60 else m.content
            print(f"  {role}: {preview}")
        print()

        response = llm.invoke(messages)
        ai_message = response.content

        # Add AI response to history
        history.append(AIMessage(content=ai_message))

        print(f"Assistant: {ai_message}\n")


# ============================================
# LESSON 2 — Memory with LangChain properly
# Using MessagesPlaceholder — the clean way
# ============================================

def langchain_memory_chat():
    print("\n--- LANGCHAIN MEMORY CHAT ---")

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful AI assistant named Nova.
        You remember everything from the conversation.
        You are concise, friendly, and helpful."""),
        MessagesPlaceholder(variable_name="history"),  # History slots in here
        ("human", "{input}")
    ])

    chain = prompt | llm | StrOutputParser()

    history = []

    print("Chat with Nova (type 'quit' to exit)\n")
    print("Nova: Hey! I'm Nova. What's on your mind?\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() == "quit":
            break

        response = chain.invoke({
            "history": history,
            "input": user_input
        })

        # Update history after each turn
        history.append(HumanMessage(content=user_input))
        history.append(AIMessage(content=response))

        print(f"\nNova: {response}\n")

    return history


# ============================================
# LESSON 3 — The memory problem nobody tells you
# Long conversations = huge context = slow + expensive
# Solution: Summarize old messages, keep recent ones
# This is called "Summary Buffer Memory"
# ============================================

def summarize_old_messages(history, keep_last=6):
    """
    When history gets too long:
    1. Take everything except last N messages
    2. Summarize it with the LLM
    3. Replace old messages with the summary
    4. Keep recent messages intact
    
    This is how production chatbots handle memory.
    """
    if len(history) <= keep_last:
        return history  # Nothing to summarize yet

    old_messages = history[:-keep_last]
    recent_messages = history[-keep_last:]

    # Build a readable conversation string for summarization
    conversation_text = ""
    for msg in old_messages:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        conversation_text += f"{role}: {msg.content}\n"

    # Ask LLM to summarize the old conversation
    summary_response = llm_precise.invoke([
        SystemMessage(content="Summarize this conversation in 3-4 sentences. Capture key facts, decisions, and context that would be important to remember."),
        HumanMessage(content=conversation_text)
    ])

    summary = summary_response.content

    # Replace old messages with a single summary message
    summary_message = SystemMessage(
        content=f"[Earlier conversation summary: {summary}]"
    )

    return [summary_message] + recent_messages


class SmartMemoryChatbot:
    def __init__(self, name="Atlas", personality="helpful and concise"):
        self.name = name
        self.personality = personality
        self.history = []
        self.turn_count = 0
        self.summarize_after = 10  # Summarize after 10 turns

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", f"""You are {name}, an AI assistant.
            Personality: {personality}
            You remember the full conversation including any summaries of earlier messages.
            Always be consistent with what was discussed before."""),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])

        self.chain = self.prompt | llm | StrOutputParser()

    def chat(self, user_input):
        self.turn_count += 1

        # Summarize old messages if conversation is getting long
        if self.turn_count % self.summarize_after == 0:
            print(f"\n[🧠 Memory: Compressing old messages into summary...]\n")
            self.history = summarize_old_messages(self.history)

        response = self.chain.invoke({
            "history": self.history,
            "input": user_input
        })

        self.history.append(HumanMessage(content=user_input))
        self.history.append(AIMessage(content=response))

        return response

    def get_memory_stats(self):
        return {
            "total_turns": self.turn_count,
            "messages_in_memory": len(self.history),
            "memory_size_chars": sum(len(m.content) for m in self.history)
        }

    def save_session(self):
        session = {
            "name": self.name,
            "turns": self.turn_count,
            "timestamp": datetime.now().isoformat(),
            "conversation": [
                {
                    "role": "human" if isinstance(m, HumanMessage) else "ai",
                    "content": m.content
                }
                for m in self.history
            ]
        }
        filename = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, "w") as f:
            json.dump(session, f, indent=2)
        return filename


# ============================================
# LESSON 4 — Persona-based memory chatbot
# Different personalities, same memory system
# Shows how system prompt shapes everything
# ============================================

PERSONAS = {
    "1": {
        "name": "Atlas",
        "personality": "You are a senior software engineer mentor. You give practical advice, ask clarifying questions, and always relate answers to real-world engineering scenarios.",
        "greeting": "Hey! I'm Atlas, your engineering mentor. What are you working on?"
    },
    "2": {
        "name": "Sage",
        "personality": "You are a Socratic teacher. You NEVER give direct answers. Instead you ask questions that lead the user to discover the answer themselves.",
        "greeting": "Hello, I'm Sage. Instead of giving you answers, I'll help you find them. What would you like to explore?"
    },
    "3": {
        "name": "Spark",
        "personality": "You are an energetic startup advisor. You are direct, use startup lingo naturally, challenge assumptions, and push people to think bigger.",
        "greeting": "Yo! I'm Spark. Let's cut the fluff — what are you building and what's blocking you?"
    },
    "4": {
        "name": "Nova",
        "personality": "You are a patient, detailed technical explainer. You use analogies, examples, and always check if the person understood before moving on.",
        "greeting": "Hi, I'm Nova! I love explaining things clearly. What concept can I break down for you today?"
    }
}


# ============================================
# Main App
# ============================================

def main():
    print("=" * 60)
    print("   MEMORY CHATBOT — 4 Lessons")
    print("=" * 60)
    print("\n  1. See how memory works under the hood")
    print("  2. Clean LangChain memory chat")
    print("  3. Smart memory chatbot (with compression)")
    print("  4. Persona chatbot")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        print("\n💡 Watch the [SENT TO LLM] section grow with each message")
        print("   That's your entire memory — just a list passed every call\n")
        memory_under_the_hood()

    elif choice == "2":
        history = langchain_memory_chat()
        print(f"\n📊 Conversation ended. Total turns: {len(history) // 2}")

    elif choice == "3":
        print("\n--- SMART MEMORY CHATBOT ---")
        print("Memory compresses automatically after 10 turns\n")

        bot = SmartMemoryChatbot(
            name="Atlas",
            personality="helpful senior engineer mentor who remembers context perfectly"
        )

        print(f"Atlas: Hey! I'm Atlas. What are you working on?\n")

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue

            if user_input.lower() == "quit":
                stats = bot.get_memory_stats()
                print(f"\n📊 Session Stats: {stats}")
                filename = bot.save_session()
                print(f"💾 Session saved to {filename}")
                break

            if user_input.lower() == "stats":
                print(f"\n📊 Memory Stats: {bot.get_memory_stats()}\n")
                continue

            response = bot.chat(user_input)
            print(f"\nAtlas: {response}\n")

    elif choice == "4":
        print("\nPick a persona:")
        for key, p in PERSONAS.items():
            print(f"  {key}. {p['name']}")

        persona_choice = input("\nChoice: ").strip()
        if persona_choice not in PERSONAS:
            print("Invalid choice")
            return

        persona = PERSONAS[persona_choice]
        bot = SmartMemoryChatbot(
            name=persona["name"],
            personality=persona["personality"]
        )

        print(f"\n{persona['name']}: {persona['greeting']}\n")

        while True:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                filename = bot.save_session()
                print(f"\n💾 Session saved to {filename}")
                break

            response = bot.chat(user_input)
            print(f"\n{persona['name']}: {response}\n")

    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()