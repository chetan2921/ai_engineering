import os
import json
import re
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ============================================
# FEW-SHOT EXAMPLES
# This is your "training data" — just examples
# in the prompt. Quality of examples = quality
# of output. This is the real skill here.
# ============================================

FEW_SHOT_EXAMPLES = [
    {
        "ticket": "I can't log into my account, I've tried resetting my password 3 times and it's still not working!!",
        "output": {
            "category": "Authentication",
            "priority": "High",
            "sentiment": "Frustrated",
            "suggested_team": "Technical Support",
            "auto_reply": "We're sorry you're having trouble logging in. Our team will reset your account manually within 1 hour."
        }
    },
    {
        "ticket": "Hi, just wanted to say your app is amazing. Love the new dashboard update!",
        "output": {
            "category": "Feedback",
            "priority": "Low",
            "sentiment": "Happy",
            "suggested_team": "None",
            "auto_reply": "Thank you so much for the kind words! We'll pass this along to the team."
        }
    },
    {
        "ticket": "I was charged twice for my subscription this month. Please refund immediately.",
        "output": {
            "category": "Billing",
            "priority": "Urgent",
            "sentiment": "Angry",
            "suggested_team": "Billing",
            "auto_reply": "We sincerely apologize for the double charge. Our billing team will process your refund within 24 hours."
        }
    },
    {
        "ticket": "How do I export my data to CSV? I looked in settings but couldn't find it.",
        "output": {
            "category": "How-To",
            "priority": "Low",
            "sentiment": "Neutral",
            "suggested_team": "Customer Success",
            "auto_reply": "Great question! You can export your data by going to Settings → Data → Export → CSV. Let us know if you need help."
        }
    },
    {
        "ticket": "Your app has been down for 2 hours and I'm losing business because of this. This is unacceptable.",
        "output": {
            "category": "Outage",
            "priority": "Urgent",
            "sentiment": "Angry",
            "suggested_team": "Engineering",
            "auto_reply": "We sincerely apologize for the disruption. Our engineering team is actively working on this. We'll update you every 30 minutes."
        }
    },
    {
        "ticket": "I think someone hacked my account, there are charges I didn't make!",
        "output": {
            "category": "Security",
            "priority": "Urgent",
            "sentiment": "Panicked",
            "suggested_team": "Security Strategy",
            "auto_reply": "We take security very seriously. We have temporarily locked your account to prevent further charges and a security specialist will contact you within 15 minutes."
        }
    },
    {
        "ticket": "The export button stopped working after your update.",
        "output": {
            "category": "Bug",
            "priority": "High",
            "sentiment": "Frustrated",
            "suggested_team": "Engineering",
            "auto_reply": "Thanks for reporting this! Our engineering team has been notified of the issue with the export functionality and is investigating."
        }
    }
]


# ============================================
# Build the few-shot prompt dynamically
# This is the key function — learn this pattern
# ============================================

def build_few_shot_prompt(examples):
    """
    Converts your examples list into a formatted
    prompt that teaches the LLM the pattern.
    """
    prompt = "You are a customer support ticket classifier.\n\n"
    prompt += "Here are examples of how to classify tickets:\n\n"
    
    for i, example in enumerate(examples, 1):
        prompt += f"Example {i}:\n"
        prompt += f"Ticket: {example['ticket']}\n"
        prompt += f"Output: {json.dumps(example['output'])}\n\n"
    
    prompt += "Now classify the new ticket below using the exact same JSON format.\n"
    prompt += "Return ONLY valid JSON. No markdown. No explanation."
    
    return prompt


# ============================================
# Classifier — Zero-shot vs Few-shot comparison
# ============================================

def zero_shot_classify(ticket):
    """No examples — just instructions"""
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": """Classify this support ticket and return JSON with:
                - category
                - priority  
                - sentiment
                - suggested_team
                - auto_reply
                Return ONLY JSON."""
            },
            {
                "role": "user",
                "content": ticket
            }
        ],
        temperature=0
    )
    raw = response.choices[0].message.content
    return safe_parse(raw)


def few_shot_classify(ticket, examples=FEW_SHOT_EXAMPLES):
    """With examples — the LLM learns the exact pattern"""
    system_prompt = build_few_shot_prompt(examples)
    
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": f"Ticket: {ticket}"
            }
        ],
        temperature=0
    )
    raw = response.choices[0].message.content
    return safe_parse(raw)


def safe_parse(raw):
    cleaned = re.sub(r'```json\s*', '', raw)
    cleaned = re.sub(r'```\s*', '', cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"error": "Parse failed", "raw": raw}


# ============================================
# Batch processor — classify multiple tickets
# This is how you'd use it in a real product
# ============================================

def batch_classify(tickets):
    results = []
    for i, ticket in enumerate(tickets, 1):
        print(f"  Processing ticket {i}/{len(tickets)}...")
        result = few_shot_classify(ticket)
        results.append({
            "ticket": ticket,
            "classification": result
        })
    return results


# ============================================
# Test Tickets — these are NEW, not in examples
# The LLM has never seen these but will classify
# them correctly because of the examples
# ============================================

TEST_TICKETS = [
    "My payment keeps failing, I've tried 4 different cards",
    "Can you add a dark mode? Would really help at night",
    "URGENT: All my data is gone after the last update!!!",
    "Thanks for the quick response yesterday, very helpful team",
    "How do I add team members to my workspace?",
    "You charged me for a plan I never signed up for, I want a refund NOW"
]


# ============================================
# Main App
# ============================================

def main():
    print("=" * 60)
    print("   FEW-SHOT SUPPORT TICKET CLASSIFIER")
    print("=" * 60)

    print("\nWhat do you want to do?")
    print("  1. Compare Zero-shot vs Few-shot on one ticket")
    print("  2. Classify all test tickets (batch)")
    print("  3. Enter your own ticket")
    print("  4. See the few-shot prompt that gets built")

    choice = input("\nChoice: ").strip()

    if choice == "1":
        print("\nPick a test ticket:")
        for i, t in enumerate(TEST_TICKETS, 1):
            print(f"  {i}. {t}")
        pick = int(input("\nChoice: ")) - 1
        ticket = TEST_TICKETS[pick]

        print(f"\nTicket: {ticket}")

        print("\n" + "-"*60)
        print("ZERO-SHOT (no examples):")
        print("-"*60)
        zero = zero_shot_classify(ticket)
        print(json.dumps(zero, indent=2))

        print("\n" + "-"*60)
        print("FEW-SHOT (with examples):")
        print("-"*60)
        few = few_shot_classify(ticket)
        print(json.dumps(few, indent=2))

        print("\n💡 Notice: Few-shot auto_reply matches the tone/style of your examples.")
        print("   Zero-shot is generic. Few-shot is on-brand.")

    elif choice == "2":
        print("\n⏳ Classifying all tickets...\n")
        results = batch_classify(TEST_TICKETS)
        
        print("\n" + "="*60)
        print("BATCH RESULTS")
        print("="*60)
        for r in results:
            c = r["classification"]
            print(f"\n📩 {r['ticket']}")
            print(f"   Category: {c.get('category')} | Priority: {c.get('priority')} | Sentiment: {c.get('sentiment')}")
            print(f"   Team: {c.get('suggested_team')}")
            print(f"   Reply: {c.get('auto_reply')}")

        # Save results
        with open("batch_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print("\n💾 Full results saved to batch_results.json")

    elif choice == "3":
        ticket = input("\nEnter your ticket: ").strip()
        print("\n⏳ Classifying...")
        result = few_shot_classify(ticket)
        print("\n✅ Result:")
        print(json.dumps(result, indent=2))

    elif choice == "4":
        print("\n" + "="*60)
        print("THE FEW-SHOT PROMPT (what actually gets sent to the LLM):")
        print("="*60)
        print(build_few_shot_prompt(FEW_SHOT_EXAMPLES))


if __name__ == "__main__":
    main()