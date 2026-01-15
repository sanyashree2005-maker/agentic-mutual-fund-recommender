from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import Dict, Any, List


@tool
def compare_mutual_funds(
    user_query: str,
    retrieved_docs: List[Any],
) -> Dict[str, Any]:
    """
    Tool-based Comparison Agent

    Compares mutual funds using ONLY retrieved RAG documents.
    Prevents hallucination and gracefully handles missing data.
    """

    # ✅ Safety check: No retrieved data
    if not retrieved_docs:
        return {
            "comparison": "This information is not available in the dataset for comparison.",
            "sources": [],
            "confidence": "Low"
        }

    # Initialize LLM (tool owns its execution)
    llm = ChatGroq(
        model="llama-3.1-8b-instant"
,
        temperature=0
    )

    context_blocks = []
    sources = []

    for i, doc in enumerate(retrieved_docs, start=1):
        context_blocks.append(f"[Source {i}] {doc.page_content}")
        sources.append("MFAPI – https://api.mfapi.in/mf")

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a financial comparison agent.

STRICT RULES:
- Use ONLY the data provided in the sources below
- Do NOT use prior or external knowledge
- If data is insufficient, explicitly say so
- Cite statements using [Source X]

Sources:
{context}

User Query:
{user_query}
"""

    response = llm.invoke(prompt)

    return {
        "comparison": response.content,
        "sources": sources,
        "confidence": "High" if len(retrieved_docs) >= 2 else "Medium"
    }