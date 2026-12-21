"""
Tool registry — all agent tools defined here.

TOOL DESIGN PRINCIPLES:
1. Single responsibility: each tool does one thing
2. Fail gracefully: return error string, don't raise (agent should handle)
3. Deterministic: same input → same output (or clearly note non-determinism)
4. Fast: tools should return in < 2s; async for I/O-bound tools
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import List

try:
    from langchain.tools import tool
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    def tool(func):  # stub decorator
        return func


@tool
def calculator(expression: str) -> str:
    """
    Evaluate a mathematical expression safely.
    Supports: +, -, *, /, **, sqrt, sin, cos, log, abs, round.
    Example: calculator("sqrt(144) + 2**8")
    """
    allowed = {
        "__builtins__": {},
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "abs": abs,
        "round": round,
        "pi": math.pi,
        "e": math.e,
    }
    try:
        result = eval(expression, allowed)  # noqa: S307 — restricted namespace
        return str(round(result, 8) if isinstance(result, float) else result)
    except Exception as e:
        return f"Error: {e}"


@tool
def datetime_tool(query: str) -> str:
    """
    Get current date and time, or compute date differences.
    Examples: "now", "today", "days since 2024-01-01", "days until 2025-12-31"
    """
    now = datetime.now(timezone.utc)
    q = query.lower().strip()

    if q in ("now", "today", "current time"):
        return now.strftime("%Y-%m-%d %H:%M:%S UTC")

    # Date arithmetic
    since_match = re.search(r"(?:days?\s+since|since)\s+(\d{4}-\d{2}-\d{2})", q)
    until_match = re.search(r"(?:days?\s+until|until)\s+(\d{4}-\d{2}-\d{2})", q)

    if since_match:
        try:
            past = datetime.fromisoformat(since_match.group(1)).replace(tzinfo=timezone.utc)
            return f"{(now - past).days} days since {since_match.group(1)}"
        except ValueError as e:
            return f"Error parsing date: {e}"

    if until_match:
        try:
            future = datetime.fromisoformat(until_match.group(1)).replace(tzinfo=timezone.utc)
            return f"{(future - now).days} days until {until_match.group(1)}"
        except ValueError as e:
            return f"Error parsing date: {e}"

    return f"Current UTC: {now.isoformat()}"


@tool
def json_formatter(data: str) -> str:
    """
    Parse and pretty-print a JSON string. Returns formatted JSON or an error.
    Useful for the agent to format structured data for the user.
    """
    try:
        parsed = json.loads(data)
        return json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError as e:
        return f"Invalid JSON: {e}"


@tool
def unit_converter(query: str) -> str:
    """
    Convert between common units.
    Examples: "100 km to miles", "72 kg to lbs", "37 celsius to fahrenheit"
    """
    conversions = {
        ("km", "miles"): lambda x: x * 0.621371,
        ("miles", "km"): lambda x: x * 1.60934,
        ("kg", "lbs"): lambda x: x * 2.20462,
        ("lbs", "kg"): lambda x: x * 0.453592,
        ("celsius", "fahrenheit"): lambda x: x * 9/5 + 32,
        ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
        ("km", "m"): lambda x: x * 1000,
        ("m", "km"): lambda x: x / 1000,
        ("inr", "usd"): lambda x: x / 85.0,
        ("usd", "inr"): lambda x: x * 85.0,
    }

    q = query.lower()
    match = re.search(r"([\d.]+)\s*(\w+)\s+to\s+(\w+)", q)
    if not match:
        return "Format: '<number> <from_unit> to <to_unit>'"

    value = float(match.group(1))
    from_unit = match.group(2)
    to_unit = match.group(3)

    fn = conversions.get((from_unit, to_unit))
    if fn:
        result = fn(value)
        return f"{value} {from_unit} = {round(result, 4)} {to_unit}"
    return f"Unsupported conversion: {from_unit} → {to_unit}"


@tool
def web_search_stub(query: str) -> str:
    """
    Search the web for information. (Stub — in production, use SerpAPI or Tavily.)
    Returns mock results for demonstration.
    """
    return (
        f"[Web search results for '{query}']\n"
        "Note: This is a stub. In production, integrate with SerpAPI, Tavily, or Brave Search API.\n"
        "Real integration: set SERPAPI_KEY environment variable and use langchain_community.tools.SerpAPIWrapper"
    )


def get_all_tools() -> List:
    """Return all available tools for agent initialization."""
    return [calculator, datetime_tool, json_formatter, unit_converter, web_search_stub]
