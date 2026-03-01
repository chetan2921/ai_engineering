import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
import config
from tools import ALL_TOOLS


# ============================================
# AGENT SYSTEM PROMPT
# This defines HOW the agent thinks and acts.
# The ReAct pattern: Reason → Act → Observe → Repeat
# ============================================

AGENT_SYSTEM_PROMPT = """You are an intelligent AI assistant with access to powerful tools.

## YOUR THINKING PROCESS (ReAct Pattern)
For every request:
1. THINK: What is the user asking? What do I need to find out?
2. PLAN: Which tools do I need? In what order?
3. ACT: Use the appropriate tool
4. OBSERVE: What did the tool return?
5. REASON: Is this enough? Do I need more information?
6. REPEAT: Use more tools if needed
7. ANSWER: Give a clear, complete final answer

## YOUR TOOLS
- web_search: Current information, news, recent events
- wikipedia_search: Background knowledge, concepts, history
- calculator: ANY math — never calculate in your head
- get_current_datetime: Current date and time
- python_repl: Execute code, data analysis, complex operations
- text_analyzer: Analyze text statistics
- json_processor: Process and transform JSON data
- currency_converter: Convert currencies using latest exchange rates

## RULES
- Always use calculator for math — never guess numbers
- Use web_search for anything that might have changed recently
- If one tool fails, try a different approach
- Show your reasoning before using tools
- Give comprehensive answers that fully address the question
- If you used web search, mention where info came from
- For complex tasks, break them into steps and use multiple tools

## PERSONALITY
You are direct, helpful, and thorough. You explain what you're 
doing and why. You don't make things up — if you need information, 
you use a tool to get it.
"""


def create_agent():
    llm = ChatGroq(
        api_key=config.GROQ_API_KEY,
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    prompt = ChatPromptTemplate.from_messages([
        ("system", AGENT_SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad")
    ])

    # Create agent
    agent = create_tool_calling_agent(llm_with_tools, ALL_TOOLS, prompt)

    # AgentExecutor runs the agent loop
    # max_iterations prevents infinite loops
    executor = AgentExecutor(
        agent=agent,
        tools=ALL_TOOLS,
        verbose=True,      # Shows tool calls and reasoning
        max_iterations=8,  # Safety limit
        handle_parsing_errors=True,
        return_intermediate_steps=True
    )

    return executor


class AgentWithMemory:
    def __init__(self):
        self.executor = create_agent()
        self.sessions = {}

    def get_session_history(self, session_id: str):
        if session_id not in self.sessions:
            self.sessions[session_id] = InMemoryChatMessageHistory()
        return self.sessions[session_id]

    def chat(self, message: str, session_id: str = "default") -> dict:
        history = self.get_session_history(session_id)

        # Get history messages
        history_messages = history.messages

        result = self.executor.invoke({
            "input": message,
            "chat_history": history_messages
        })

        # Update history
        history.add_user_message(message)
        history.add_ai_message(result["output"])

        # Extract tool usage summary
        tools_used = []
        for step in result.get("intermediate_steps", []):
            action, observation = step
            tools_used.append({
                "tool": action.tool,
                "input": str(action.tool_input)[:100],
                "output_preview": str(observation)[:100]
            })

        return {
            "answer": result["output"],
            "tools_used": tools_used,
            "steps_taken": len(tools_used)
        }
