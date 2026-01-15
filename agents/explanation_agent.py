from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import Dict, Any, List


@tool
def explain_recommendation(
    recommendation: str,
    retrieved_docs: List[Any],
) -> Dict[str, str]:
    """
    Enhanced Explanation Agent (Paragraph-Based, RAG-Grounded)

    - Explains WHY the recommendation fits the user
    - Uses clear paragraphs instead of repeating recommendations
    - Adds important notes only when required
    """

    # ---------- SAFETY CHECK ----------
    if not recommendation or not retrieved_docs:
        return {
            "explanation": (
                "A detailed explanation cannot be provided because "
                "sufficient supporting data is not available in the dataset."
            )
        }

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    # ---------- BUILD CONTEXT ----------
    context_blocks = [
        f"[Source {i}] {doc.page_content}"
        for i, doc in enumerate(retrieved_docs, start=1)
    ]
    context = "\n\n".join(context_blocks)

    # ---------- PROMPT (KEY CHANGE) ----------
    prompt = f"""
You are an explanation agent in a mutual fund advisory system.

PURPOSE:
Explain WHY the recommendation makes sense, not WHAT the recommendation is.

STRICT RULES:
- Use ONLY the information provided in the Sources section
- Do NOT repeat the recommendation verbatim
- Do NOT introduce new financial advice
- Do NOT make guarantees
- Cite facts using [Source X]
- Write in clear, human-friendly paragraphs

STRUCTURE YOUR RESPONSE AS:
1. A short paragraph explaining the overall reasoning
2. A paragraph linking risk, horizon, and stability
3. If relevant, an "Important Notes" section (optional)

Sources:
{context}

Recommendation (for context only, do not repeat):
{recommendation}

TASK:
Provide a clear explanation in paragraph form that helps the user
understand the reasoning behind the recommendation.
"""

    response = llm.invoke(prompt)
    explanation = response.content.strip()

    # ---------- FALLBACK ----------
    if not explanation:
        explanation = (
            "The available data does not provide enough clarity to "
            "fully explain the recommendation."
        )

    return {
        "explanation": explanation
    }
