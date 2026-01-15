from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import Dict


@tool
def classify_intent(user_query: str) -> Dict[str, str]:
    """
    Tool-based Intent Classification Agent

    Produces STRICT routing labels required by LangGraph.
    """

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    prompt = f"""
Classify the user intent into exactly ONE of the following labels.
Return ONLY the label name.

Labels:
- recommendation
- explanation
- comparison
- risk_analysis
- exit

User Query:
{user_query}
"""

    response = llm.invoke(prompt)
    raw_intent = response.content.lower().strip()

    # ✅ STRICT NORMALIZATION (CRITICAL FOR LANGGRAPH)
    if "compare" in raw_intent:
        intent = "comparison"
    elif "explain" in raw_intent or "why" in raw_intent:
        intent = "explanation"
    elif "risk" in raw_intent:
        intent = "risk_analysis"
    elif any(word in raw_intent for word in ["exit", "bye", "hello"]):
        intent = "exit"
    else:
        intent = "recommendation"

    return {
        "intent": intent
    }