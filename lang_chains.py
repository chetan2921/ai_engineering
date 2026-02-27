import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from pydantic import BaseModel, Field
from typing import List

load_dotenv()


# ============================================
# SETUP — One LLM instance, reuse everywhere
# This is how you do it in production
# ============================================

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0.7  # Creative tasks — higher temp
)

llm_precise = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.3-70b-versatile",
    temperature=0  # Structured tasks — zero temp
)


# ============================================
# LESSON 1 — The simplest chain
# prompt | llm | parser
# This pipe operator is everything in LangChain
# ============================================

def simple_chain_demo():
    print("\n--- SIMPLE CHAIN ---")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a {tone} blog writer who writes concise, engaging content."),
        ("user", "Write a short intro paragraph about: {topic}")
    ])

    # The chain — left to right, output of one feeds into next
    chain = prompt | llm | StrOutputParser()

    result = chain.invoke({
        "tone": "casual and witty",
        "topic": "why AI engineers are the new rockstars"
    })

    print(result)
    return chain


# ============================================
# LESSON 2 — Structured output with Pydantic
# Instead of raw text, get a Python object back
# ============================================

class BlogPost(BaseModel):
    title: str = Field(description="Catchy blog post title")
    hook: str = Field(description="Opening sentence that grabs attention")
    sections: List[str] = Field(description="List of 3-4 main section headings")
    conclusion: str = Field(description="One line conclusion/CTA")
    tags: List[str] = Field(description="5 SEO tags")
    read_time_minutes: int = Field(description="Estimated read time")


def structured_blog_chain():
    print("\n--- STRUCTURED BLOG GENERATOR ---")

    parser = JsonOutputParser(pydantic_object=BlogPost)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert blog strategist. 
        Return ONLY valid JSON matching this format:
        {format_instructions}"""),
        ("user", "Create a blog post structure for topic: {topic}\nTarget audience: {audience}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm_precise | parser

    result = chain.invoke({
        "topic": "How Flutter developers can transition into AI Engineering",
        "audience": "Mobile developers with 2-3 years experience"
    })

    return result


# ============================================
# LESSON 3 — Sequential Chain
# Output of chain 1 becomes input of chain 2
# This is where LangChain really shines
# ============================================

def sequential_chain():
    print("\n--- SEQUENTIAL CHAIN ---")
    print("Step 1 generates outline → Step 2 writes the full post\n")

    # Chain 1: Generate outline
    outline_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a content strategist. Create a detailed blog outline."),
        ("user", "Topic: {topic}\nAudience: {audience}\nReturn a structured outline with 4 sections.")
    ])
    outline_chain = outline_prompt | llm | StrOutputParser()

    # Chain 2: Write full post from outline
    writing_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert blog writer. Write engaging, informative content."),
        ("user", """Write a full blog post based on this outline:
        
{outline}

Original topic: {topic}
Make it conversational, practical, and around 400 words.""")
    ])
    writing_chain = writing_prompt | llm | StrOutputParser()

    # Connect them — outline output feeds into writing chain
    full_chain = (
        {"outline": outline_chain, "topic": RunnablePassthrough()}
        | RunnableLambda(lambda x: {
            "outline": x["outline"],
            "topic": x["topic"]["topic"]
        })
        | writing_chain
    )

    result = full_chain.invoke({
        "topic": "Why every Flutter developer should learn AI Engineering in 2025",
        "audience": "Flutter developers"
    })

    return result


# ============================================
# LESSON 4 — Streaming
# In production you ALWAYS stream — users
# hate waiting for the full response
# ============================================

def streaming_chain():
    print("\n--- STREAMING CHAIN ---")
    print("Watch the response appear word by word:\n")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a {tone} writer."),
        ("user", "{request}")
    ])

    chain = prompt | llm | StrOutputParser()

    # Stream the output — each chunk prints as it arrives
    for chunk in chain.stream({
        "tone": "motivational",
        "request": "Write a 100 word motivational message for a developer learning AI engineering"
    }):
        print(chunk, end="", flush=True)
    print("\n")


# ============================================
# FULL APP — Blog Post Generator
# Combines everything above into a real tool
# ============================================

def blog_generator_app():
    print("=" * 60)
    print("   AI BLOG POST GENERATOR")
    print("=" * 60)

    topic = input("\nEnter blog topic: ").strip()
    audience = input("Target audience: ").strip()
    tone = input("Tone (casual/professional/technical): ").strip()

    print("\nWhat do you want?")
    print("  1. Quick structure (JSON outline)")
    print("  2. Full blog post (streaming)")
    print("  3. Both")

    choice = input("\nChoice: ").strip()

    if choice in ["1", "3"]:
        print("\n⏳ Generating structure...")
        parser = JsonOutputParser(pydantic_object=BlogPost)
        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert blog strategist.
            Return ONLY valid JSON matching this format:
            {format_instructions}"""),
            ("user", "Topic: {topic}\nAudience: {audience}\nTone: {tone}")
        ]).partial(format_instructions=parser.get_format_instructions())

        chain = prompt | llm_precise | parser
        structure = chain.invoke({
            "topic": topic,
            "audience": audience,
            "tone": tone
        })

        print("\n✅ Blog Structure:")
        print(f"  Title: {structure['title']}")
        print(f"  Hook: {structure['hook']}")
        print(f"  Sections: {', '.join(structure['sections'])}")
        print(f"  Tags: {', '.join(structure['tags'])}")
        print(f"  Read time: {structure['read_time_minutes']} mins")

    if choice in ["2", "3"]:
        print("\n⏳ Writing full post (streaming):\n")
        print("-" * 60)

        prompt = ChatPromptTemplate.from_messages([
            ("system", f"You are a {tone} blog writer. Write engaging, practical content."),
            ("user", """Write a complete blog post about: {topic}
            Target audience: {audience}
            Length: ~500 words
            Make it actionable with real examples.""")
        ])

        chain = prompt | llm | StrOutputParser()

        for chunk in chain.stream({"topic": topic, "audience": audience}):
            print(chunk, end="", flush=True)

        print("\n" + "-" * 60)

        # Save to file
        save = input("\n💾 Save to file? (y/n): ").strip()
        if save == "y":
            filename = f"blog_{topic[:20].replace(' ', '_')}.txt"
            final = chain.invoke({"topic": topic, "audience": audience})
            with open(filename, "w") as f:
                f.write(final)
            print(f"Saved to {filename}")


# ============================================
# Main
# ============================================

def main():
    print("=" * 60)
    print("   LANGCHAIN CHAINS — LESSON RUNNER")
    print("=" * 60)
    print("\n  1. Simple chain demo")
    print("  2. Structured blog (JSON output)")
    print("  3. Sequential chain (outline → full post)")
    print("  4. Streaming demo")
    print("  5. Full blog generator app")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        simple_chain_demo()
    elif choice == "2":
        result = structured_blog_chain()
        import json
        print(json.dumps(result, indent=2))
    elif choice == "3":
        result = sequential_chain()
        print(result)
    elif choice == "4":
        streaming_chain()
    elif choice == "5":
        blog_generator_app()
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()