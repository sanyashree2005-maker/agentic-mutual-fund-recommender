from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import Dict, Any, List


@tool
def recommend_mutual_funds(
    user_query: str,
    user_profile: Dict[str, str],
    risk_inputs: Dict[str, Any],
    retrieved_docs: List[Any]
) -> Dict[str, str]:
    """
    Tool-based Recommendation Agent (Risk-Aware, RAG-Grounded)

    - Generates recommendations using ONLY retrieved data
    - Enforces explicit risk-profile constraints
    - Avoids hallucination and generic advice
    """

    # ---------------- SAFETY CHECK ----------------
    if not retrieved_docs:
        return {
            "recommendation": (
                "A recommendation cannot be generated because "
                "relevant fund data is not available in the dataset."
            )
        }

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    # ---------------- RISK SUMMARY ----------------
    risk_summary = f"""
Risk Profile (User Inputs):
- Risk Appetite: {risk_inputs.get("risk_appetite")}
- Investment Horizon (years): {risk_inputs.get("investment_horizon")}
- Loss Tolerance (%): {risk_inputs.get("loss_tolerance")}
- Capital Protection Priority: {risk_inputs.get("capital_protection")}
- Monthly Investment (₹): {risk_inputs.get("monthly_investment")}
- Income Stability: {risk_inputs.get("income_stability")}
- Expected Return (%): {risk_inputs.get("return_expectation")}
- Age: {risk_inputs.get("age")}

Extracted Profile:
- Risk Level: {user_profile.get("risk")}
- Horizon: {user_profile.get("investment_horizon")}
- Preference: {user_profile.get("preference")}
"""

    # ---------------- BUILD CONTEXT ----------------
    context_blocks = [
        f"[Source {i}] {doc.page_content}"
        for i, doc in enumerate(retrieved_docs, start=1)
    ]
    context = "\n\n".join(context_blocks)

    # ---------------- PROMPT ----------------
    prompt = f"""
You are a mutual fund recommendation agent in an agentic AI system.

STRICT RULES (NON-NEGOTIABLE):
- Use ONLY the information provided in the Sources section
- Do NOT use external knowledge or assumptions
- Recommendations MUST respect the user's risk profile
- If the data does not support a confident recommendation, say so clearly
- Do NOT provide investment guarantees or financial advice
- Cite facts using [Source X]
- Keep the response structured and concise

User Query:
{user_query}

Risk Profile:
{risk_summary}

Sources:
{context}

TASK:
Based on the risk profile and available data, recommend suitable mutual fund
categories or schemes. If constraints are conflicting or data is insufficient,
explicitly mention the limitation.
"""

    response = llm.invoke(prompt)
    recommendation = response.content.strip()

    # ---------------- FALLBACK ----------------
    if not recommendation:
        recommendation = (
            "The retrieved data does not provide sufficient evidence "
            "to generate a clear recommendation."
        )

    return {
        "recommendation": recommendation
    }
