import streamlit as st
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from orchestrator.graph import build_graph

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Agentic AI – Mutual Fund Recommender",
    layout="wide"
)

st.title("🤖 Agentic AI – Mutual Fund Recommender")
st.caption(
    "A tool-based, LangGraph-orchestrated AI system using multi-source RAG and risk profiling."
)

# -------------------------------------------------
# Session State Init
# -------------------------------------------------
if "graph" not in st.session_state:
    st.session_state.graph = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------------------------------
# Load LLM & Embeddings (ONCE)
# -------------------------------------------------
@st.cache_resource
def load_resources():
    llm = ChatGroq(
        api_key=st.secrets["GROQ_API_KEY"],
        model="llama3-8b-8192",
        temperature=0
    )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return llm, embeddings


llm, embeddings = load_resources()

# -------------------------------------------------
# Build LangGraph (ONCE)
# -------------------------------------------------
if st.session_state.graph is None:
    st.session_state.graph = build_graph()

graph = st.session_state.graph

# -------------------------------------------------
# 🎛️ Risk Profile Customization Panel
# -------------------------------------------------
with st.sidebar:
    st.header("🎛️ Risk Profile Settings")

    risk_inputs = {
        "risk_appetite": st.slider(
            "Risk Appetite", 1, 10, 5
        ),
        "investment_horizon": st.slider(
            "Investment Horizon (years)", 1, 20, 10
        ),
        "loss_tolerance": st.slider(
            "Loss Tolerance (%)", 5, 40, 20
        ),
        "capital_protection": st.slider(
            "Capital Protection Priority", 1, 10, 5
        ),
        "monthly_investment": st.slider(
            "Monthly Investment Capacity (₹)", 1000, 100000, 10000, step=1000
        ),
        "income_stability": st.slider(
            "Income Stability (1 = stable, 10 = irregular)", 1, 10, 3
        ),
        "return_expectation": st.slider(
            "Expected Annual Return (%)", 6, 20, 12
        ),
        "age": st.slider(
            "Age", 18, 65, 25
        )
    }

# -------------------------------------------------
# Chat Input
# -------------------------------------------------
query = st.chat_input(
    "Ask about mutual fund investments (e.g., 'Suggest funds for medium risk')"
)

if query:
    st.session_state.chat_history.append(
        {"role": "user", "content": query}
    )

    with st.spinner("🤖 Agents are reasoning..."):
        initial_state = {
            "user_query": query,
            "embeddings": embeddings,
            "risk_inputs": risk_inputs,
            "intent": "",
            "user_profile": {},
            "retrieved_docs": [],
            "recommendation": "",
            "explanation": "",
            "comparison": "",
            "sources": [],
            "confidence": "",
            "follow_up": ""
        }

        result = graph.invoke(initial_state)

    # ---------------- EXIT ----------------
    if result.get("intent") == "exit":
        st.info("👋 Thank you! The session has ended.")
        st.stop()

    # ---------------- PROFILE ----------------
    if result.get("user_profile"):
        st.subheader("👤 Investor Profile (Extracted)")
        st.json(result["user_profile"])

    # ---------------- RECOMMENDATION ----------------
    if result.get("recommendation"):
        st.subheader("📌 Recommendation")
        st.write(result["recommendation"])

    # ---------------- EXPLANATION ----------------
    if result.get("explanation"):
        st.subheader("🧠 Explanation")
        st.write(result["explanation"])

    # ---------------- COMPARISON ----------------
    if result.get("comparison"):
        st.subheader("📊 Comparison")
        st.write(result["comparison"])

    # ---------------- SOURCES ----------------
    if result.get("sources"):
        st.subheader("🔗 Data Sources Used")
        for src in result["sources"]:
            st.markdown(f"- {src}")

    # ---------------- CONFIDENCE ----------------
    if result.get("confidence"):
        st.metric("📊 Recommendation Confidence", result["confidence"])

    # ---------------- RAG CONTEXT ----------------
    with st.expander("📄 Retrieved Fund Data (RAG Context)"):
        for i, doc in enumerate(result.get("retrieved_docs", []), start=1):
            st.markdown(f"**Document {i}:**")
            st.text(doc.page_content)

    # ---------------- CONTINUATION ----------------
    if result.get("follow_up"):
        st.info(result["follow_up"])

# -------------------------------------------------
# Chat History
# -------------------------------------------------
with st.expander("💬 Conversation History"):
    for msg in st.session_state.chat_history:
        st.markdown(f"**{msg['role'].capitalize()}:** {msg['content']}")