Here’s a **clean, professional `README.md`** you can directly paste into your project.
It’s written to sound **confident, technical, and interview-ready** (not cringe).

---

# 🤖 Agentic AI – Mutual Fund Recommendation System

An **Agentic AI–powered mutual fund recommendation system** built using **LangGraph**, **tool-based agents**, and **multi-source RAG (Retrieval-Augmented Generation)**.
The system combines **web data**, **investor risk profiling**, and **deterministic agent orchestration** to deliver **explainable and safe investment insights**.

---

## 🚀 Key Features

* **Tool-Based Agent Architecture**
  Each agent is implemented as a callable tool with a single responsibility.

* **LangGraph Orchestration**
  Deterministic routing between agents based on user intent.

* **Risk Profile Customization Panel**
  Slider-based risk inputs for personalized recommendations.

* **Multi-Source RAG**
  Data retrieved from authoritative financial sources:

  * MFAPI (scheme metadata & NAV history)
  * AMFI (official NAV data)
  * SEBI (regulatory context)
  * RBI (macroeconomic context)

* **Explainable AI**
  All recommendations and comparisons are grounded in retrieved data with explicit citations.

* **Hallucination-Safe Design**
  Agents operate strictly on retrieved documents and structured inputs.

---

## 🧠 System Architecture

**Agents (as Tools):**

* Intent Classification Agent
* User Profile Extraction Agent
* Retrieval (RAG) Agent
* Recommendation Agent (risk-aware)
* Explanation Agent
* Comparison Agent
* Continuation Controller Agent

**Orchestration:**

* Implemented using **LangGraph**
* Conditional routing based on normalized intent labels

---

## 🎛️ Risk Profiling Inputs

The system collects explicit investor preferences via UI sliders:

* Risk appetite
* Investment horizon
* Loss tolerance
* Capital protection priority
* Monthly investment capacity
* Income stability
* Return expectations
* Age

These inputs are used by downstream agents to enforce **risk-aligned recommendations**.

---

## 🗂️ Project Structure

```
agentic-mutual-funds/
│
├── app.py
├── requirements.txt
├── README.md
│
├── agents/
│   ├── intent_agent.py
│   ├── user_profile_agent.py
│   ├── retrieval_agent.py
│   ├── recommendation_agent.py
│   ├── explanation_agent.py
│   ├── comparison_agent.py
│   └── continuation_agent.py
│
├── orchestrator/
│   └── graph.py
│
└── .streamlit/
    └── secrets.toml
```

---

## ⚙️ Setup Instructions

### 1️⃣ Clone / Open the Project

```bash
cd agentic-mutual-funds
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Add API Key

Create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

### 5️⃣ Run the App

```bash
streamlit run app.py
```

---

## 🧪 How It Works (Flow)

1. User enters a query and adjusts risk sliders
2. Intent agent classifies the request
3. User profile is extracted from natural language
4. Relevant financial data is retrieved using RAG
5. Recommendation / explanation / comparison is generated
6. Sources and confidence are displayed
7. Continuation agent manages conversation flow

---

## 🔒 Safety & Design Principles

* No financial advice generation beyond retrieved data
* Deterministic agent outputs
* Explicit source grounding
* Graceful handling of missing or insufficient data
* Clear separation of concerns

---

## 🎓 Use Cases

* Academic projects & demonstrations
* Agentic AI architecture learning
* RAG-based financial systems
* Interview & viva presentations

---

## 📌 Disclaimer

This project is for **educational and research purposes only**.
It does **not constitute financial advice**.

---

## ✨ Future Enhancements

* Portfolio allocation visualization
* Risk score badge
* Fund performance charts
* Persistent memory across sessions
* Cloud deployment

