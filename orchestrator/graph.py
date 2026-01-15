from langgraph.graph import StateGraph, END

# --------------------------------------------------
# Tool-based Node Wrappers
# --------------------------------------------------

def intent_node(state):
    from agents.intent_agent import classify_intent
    result = classify_intent.invoke({
        "user_query": state.get("user_query", "")
    })
    state.update(result)
    return state


def profile_node(state):
    from agents.user_profile_agent import extract_user_profile
    result = extract_user_profile.invoke({
        "user_query": state.get("user_query", "")
    })
    state.update(result)
    return state


def retrieval_node(state):
    from agents.retrieval_agent import retrieve_documents
    result = retrieve_documents.invoke({
        "user_query": state.get("user_query", ""),
        "embeddings": state.get("embeddings")
    })
    state.update(result)
    return state


def recommendation_node(state):
    from agents.recommendation_agent import recommend_mutual_funds
    result = recommend_mutual_funds.invoke({
        "user_query": state.get("user_query", ""),
        "user_profile": state.get("user_profile", {}),
        "retrieved_docs": state.get("retrieved_docs", []),
        "risk_inputs": state.get("risk_inputs", {})
    })
    state.update(result)
    return state


def explanation_node(state):
    from agents.explanation_agent import explain_recommendation
    result = explain_recommendation.invoke({
        "recommendation": state.get("recommendation", ""),
        "retrieved_docs": state.get("retrieved_docs", [])
    })
    state.update(result)
    return state


def comparison_node(state):
    from agents.comparison_agent import compare_mutual_funds
    result = compare_mutual_funds.invoke({
        "user_query": state.get("user_query", ""),
        "retrieved_docs": state.get("retrieved_docs", [])
    })
    state.update(result)
    return state


def continuation_node(state):
    from agents.continuation_agent import ask_to_continue
    result = ask_to_continue.invoke({})
    state.update(result)
    return state


# --------------------------------------------------
# Routing Logic
# --------------------------------------------------

def route_after_retrieval(state):
    """
    Decides next agent based on STRICT intent labels.
    Guarantees safe execution paths.
    """
    intent = state.get("intent", "recommendation")

    if intent == "comparison":
        return "compare"

    if intent in ("explanation", "risk_analysis"):
        return "recommend"

    if intent == "exit":
        return END

    return "recommend"


# --------------------------------------------------
# Graph Builder
# --------------------------------------------------

def build_graph():
    """
    Tool-Based LangGraph Orchestrator

    - Uses ONLY tool-based agents
    - Deterministic routing
    - Risk-aware & RAG-safe
    """

    graph = StateGraph(dict)

    # ----------- REGISTER NODES -----------
    graph.add_node("intent", intent_node)
    graph.add_node("profile", profile_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("recommend", recommendation_node)
    graph.add_node("explain", explanation_node)
    graph.add_node("compare", comparison_node)
    graph.add_node("continue", continuation_node)

    # ----------- ENTRY POINT -----------
    graph.set_entry_point("intent")

    # ----------- PREPARATION FLOW -----------
    graph.add_edge("intent", "profile")
    graph.add_edge("profile", "retrieve")

    # ----------- CONDITIONAL ROUTING -----------
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {
            "recommend": "recommend",
            "compare": "compare",
            END: END
        }
    )

    # ----------- POST-DECISION FLOW -----------
    graph.add_edge("recommend", "explain")
    graph.add_edge("explain", "continue")
    graph.add_edge("compare", "continue")
    graph.add_edge("continue", END)

    return graph.compile()