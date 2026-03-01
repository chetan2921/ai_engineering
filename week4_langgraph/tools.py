import json
import math
import datetime
import subprocess
import tempfile
import os
import re
from langchain_core.tools import tool
from duckduckgo_search import DDGS
import wikipedia


# ============================================
# HOW TOOLS WORK
# A tool is just a Python function with:
# 1. @tool decorator
# 2. Clear docstring (LLM reads this to decide when to use it)
# 3. Type hints (LLM knows what to pass)
#
# The docstring IS the tool's manual.
# Write it like you're explaining to a smart intern.
# ============================================


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information.
    Use this for: recent events, current prices, news,
    anything that might have changed recently, or facts
    you need to verify. Input should be a clear search query.
    """
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=4))
        if not results:
            return "No results found for this query."

        formatted = []
        for r in results:
            formatted.append(
                f"Title: {r['title']}\n"
                f"URL: {r['href']}\n"
                f"Summary: {r['body']}\n"
            )
        return "\n---\n".join(formatted)
    except Exception as e:
        return f"Search failed: {str(e)}"


@tool
def wikipedia_search(topic: str) -> str:
    """
    Get detailed information about a topic from Wikipedia.
    Use this for: historical facts, concepts, people, places,
    definitions, background information. Better than web_search
    for established knowledge. Input should be the topic name.
    """
    try:
        page = wikipedia.page(topic, auto_suggest=True)
        # Return first 1500 chars — enough context without overloading
        summary = page.content[:1500]
        return f"Title: {page.title}\nURL: {page.url}\n\nContent:\n{summary}..."
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Multiple matches found. Be more specific. Options: {e.options[:5]}"
    except wikipedia.exceptions.PageError:
        return f"No Wikipedia page found for '{topic}'. Try a different search term."
    except Exception as e:
        return f"Wikipedia search failed: {str(e)}"


@tool
def calculator(expression: str) -> str:
    """
    Evaluate mathematical expressions and calculations.
    Use this for: ANY math, arithmetic, percentages, unit
    conversions, statistics. Always use this instead of
    calculating in your head. Input should be a valid
    Python math expression like '2 + 2' or 'math.sqrt(144)'.
    """
    try:
        # Safe eval — only allow math operations
        allowed = {
            "__builtins__": {},
            "math": math,
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "sqrt": math.sqrt,
            "pi": math.pi,
            "e": math.e
        }
        result = eval(expression, allowed)
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Calculation error: {str(e)}. Check expression syntax."


@tool
def get_current_datetime(timezone: str = "UTC") -> str:
    """
    Get the current date and time.
    Use this when: user asks about current time, date,
    day of week, or when you need today's date for
    calculations. Timezone should be like 'UTC', 'IST', 'EST'.
    """
    now = datetime.datetime.utcnow()
    return (
        f"Current UTC time: {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"Day of week: {now.strftime('%A')}\n"
        f"Week number: {now.strftime('%W')}\n"
        f"Note: Add 5:30 for IST, subtract 5 for EST"
    )


@tool
def python_repl(code: str) -> str:
    """
    Execute Python code and return the output.
    Use this for: data analysis, string manipulation,
    file operations, complex calculations, generating
    data, solving programming problems. Always print
    results you want to see. Input is valid Python code.
    """
    try:
        # Write to temp file and execute
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.py',
            delete=False
        ) as f:
            f.write(code)
            temp_path = f.name

        result = subprocess.run(
            ["python3", temp_path],
            capture_output=True,
            text=True,
            timeout=10  # 10 second timeout
        )
        os.unlink(temp_path)  # Clean up

        output = result.stdout
        error = result.stderr

        if error and not output:
            return f"Error:\n{error}"
        if error:
            return f"Output:\n{output}\nWarnings:\n{error}"
        return output if output else "Code executed successfully (no output)"

    except subprocess.TimeoutExpired:
        return "Error: Code execution timed out (10s limit)"
    except Exception as e:
        return f"Execution failed: {str(e)}"


@tool
def text_analyzer(text: str) -> str:
    """
    Analyze text and return statistics.
    Use this when user wants to analyze text, count words,
    find patterns, or get text statistics. Input is the
    text to analyze.
    """
    words = text.split()
    sentences = text.split('.')
    paragraphs = text.split('\n\n')
    chars = len(text)
    chars_no_spaces = len(text.replace(' ', ''))
    avg_word_length = sum(len(w) for w in words) / len(words) if words else 0
    read_time = len(words) / 200  # Average reading speed

    # Most common words
    from collections import Counter
    word_freq = Counter(w.lower().strip('.,!?;:') for w in words)
    common = word_freq.most_common(5)

    return json.dumps({
        "word_count": len(words),
        "sentence_count": len([s for s in sentences if s.strip()]),
        "paragraph_count": len([p for p in paragraphs if p.strip()]),
        "character_count": chars,
        "characters_no_spaces": chars_no_spaces,
        "avg_word_length": round(avg_word_length, 2),
        "estimated_read_time_minutes": round(read_time, 1),
        "most_common_words": common
    }, indent=2)


@tool
def json_processor(data_and_operation: str) -> str:
    """
    Process, transform, or query JSON data.
    Use this when you need to: parse JSON, extract fields,
    transform data structures, filter lists, or manipulate
    JSON. Input format: 'OPERATION|||JSON_DATA'
    Operations: parse, keys, values, summary
    Example: 'summary|||{"name": "John", "age": 30}'
    """
    try:
        parts = data_and_operation.split("|||", 1)
        if len(parts) != 2:
            return "Error: Use format 'OPERATION|||JSON_DATA'"

        operation, json_str = parts
        data = json.loads(json_str.strip())

        if operation == "parse":
            return f"Valid JSON. Type: {type(data).__name__}\nFormatted:\n{json.dumps(data, indent=2)}"

        elif operation == "keys":
            if isinstance(data, dict):
                return f"Keys: {list(data.keys())}"
            elif isinstance(data, list):
                return f"Array with {len(data)} items"

        elif operation == "summary":
            if isinstance(data, dict):
                summary = {k: str(v)[:50] for k, v in data.items()}
                return f"Dict with {len(data)} keys:\n{json.dumps(summary, indent=2)}"
            elif isinstance(data, list):
                return f"Array with {len(data)} items. First item: {json.dumps(data[0], indent=2) if data else 'empty'}"

        elif operation == "values":
            if isinstance(data, dict):
                return f"Values: {list(data.values())}"

        return f"Unknown operation. Use: parse, keys, values, summary"

    except json.JSONDecodeError as e:
        return f"Invalid JSON: {str(e)}"
    except Exception as e:
        return f"Processing failed: {str(e)}"

@tool
def currency_converter(amount: float, from_currency: str, to_currency: str) -> str:
    """
    Convert an amount from one currency to another using the latest exchange rates.
    Input should be the amount (number) and the two 3-letter currency codes.
    It uses web_search to find the current exchange rate and calculator to compute the final amount.
    """
    try:
        # 1. Search for the current exchange rate
        query = f"exchange rate 1 {from_currency} to {to_currency}"
        search_result = web_search.invoke({"query": query})
        
        # 2. Heuristic: extract out a likely exchange rate from the text
        # Find all decimal numbers or integers
        matches = re.findall(r'\b(\d+\.\d+|\d+)\b', search_result)
        rate = None
        for match in matches:
            val = float(match)
            # Skip 1.0 (the query value) and likely years, picking the first realistic rate
            if val != 1.0 and val < 2000:
                rate = val
                break
                
        if rate is None:
            return f"Could not extract a valid exchange rate from search results. Excerpt: {search_result[:150]}..."
            
        # 3. Use calculator to do the math
        expr = f"{amount} * {rate}"
        calc_result = calculator.invoke({"expression": expr})
        
        return f"Converted {amount} {from_currency} to {to_currency}.\nExchange rate: ~{rate}\n{calc_result}"
    except Exception as e:
        return f"Currency conversion failed: {str(e)}"

# Export all tools as a list
ALL_TOOLS = [
    web_search,
    wikipedia_search,
    calculator,
    get_current_datetime,
    python_repl,
    text_analyzer,
    json_processor,
    currency_converter
]
