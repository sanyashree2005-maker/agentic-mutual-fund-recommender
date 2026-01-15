from langchain_core.tools import tool
from langchain_groq import ChatGroq
from typing import Dict


@tool
def ask_to_continue() -> Dict[str, str]:
    """
    Tool-based Continuation Agent

    Politely asks the user whether they want to continue.
    Does NOT introduce new information or financial advice.
    """

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

    prompt = """
You are a continuation controller in a financial advisory system.

STRICT RULES:
- Ask ONLY whether the user wants another recommendation, comparison, or analysis
- Do NOT add any financial advice
- Mention that the user can type 'exit' to end the session
- Keep the response short and polite
"""

    response = llm.invoke(prompt)

    follow_up = response.content.strip()

    # ✅ Safety fallback
    if not follow_up:
        follow_up = (
            "Would you like another recommendation, comparison, or analysis? "
            "You can type 'exit' to end."
        )

    return {
        "follow_up": follow_up
    }