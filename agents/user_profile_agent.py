import json
from typing import Dict
from langchain_core.tools import tool
from langchain_groq import ChatGroq


@tool
def extract_user_profile(user_query: str) -> Dict[str, Dict[str, str]]:
    """
    Tool-based User Profile Agent

    Converts natural language into a structured investor profile.
    Produces deterministic fields usable by downstream agents.
    """

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    prompt = f"""
You are a user profiling agent in a mutual fund advisory system.

TASK:
Extract a structured investor profile from the user query.

RULES:
- Use ONLY information explicitly mentioned or clearly implied
- If information is missing, mark it as "unknown"
- Return the output STRICTLY in valid JSON
- Do NOT add explanations or extra text

JSON FORMAT:
{{
  "risk": "low | medium | high | unknown",
  "investment_horizon": "short | medium | long | unknown",
  "preference": "growth | stability | tax | unknown"
}}

User Query:
{user_query}
"""

    response = llm.invoke(prompt)
    raw_output = response.content.strip()

    # ---------- SAFE JSON PARSE ----------
    try:
        profile = json.loads(raw_output)
        if not isinstance(profile, dict):
            raise ValueError
    except Exception:
        profile = {}

    # ---------- FINAL SCHEMA GUARANTEE ----------
    profile = {
        "risk": profile.get("risk", "unknown"),
        "investment_horizon": profile.get("investment_horizon", "unknown"),
        "preference": profile.get("preference", "unknown")
    }

    return {
        "user_profile": profile
    }