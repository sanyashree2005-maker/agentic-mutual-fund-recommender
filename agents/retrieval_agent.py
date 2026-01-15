import requests
from typing import Dict, Any, List
from langchain_core.tools import tool
from langchain_core.documents import Document
from langchain_chroma import Chroma

# ---------- GLOBAL CACHE (SAFE & INTENTIONAL) ----------
_VECTOR_DB = None


@tool
def retrieve_documents(
    user_query: str,
    embeddings: Any
) -> Dict[str, List[Document]]:
    """
    Tool-based Retrieval Agent (Multi-Source RAG Core)

    Retrieves relevant documents using vector search.
    Sources:
    - MFAPI (scheme metadata + NAV history)
    - AMFI (official NAV)
    - SEBI (regulatory context)
    - RBI (macro context)
    """

    global _VECTOR_DB

    if not user_query.strip():
        return {"retrieved_docs": []}

    # ---------- BUILD VECTOR STORE (ONCE) ----------
    if _VECTOR_DB is None:
        try:
            documents = []

            # ---------- 1️⃣ MFAPI SCHEME LIST ----------
            mfapi_list = "https://api.mfapi.in/mf"
            mfapi_scheme = "https://api.mfapi.in/mf/{}"
            response = requests.get(mfapi_list, timeout=10)
            response.raise_for_status()

            schemes = response.json()[:250]  # safe limit

            for s in schemes:
                scheme_code = s.get("schemeCode")
                scheme_name = s.get("schemeName")
                nav_summary = "NAV history unavailable"

                # ---------- 2️⃣ MFAPI NAV HISTORY ----------
                try:
                    nav_resp = requests.get(
                        mfapi_scheme.format(scheme_code),
                        timeout=10
                    ).json()

                    navs = nav_resp.get("data", [])[:5]
                    if navs:
                        nav_summary = ", ".join(
                            f"{n['date']}={n['nav']}" for n in navs
                        )
                except Exception:
                    pass

                text = (
                    f"Fund Name: {scheme_name}\n"
                    f"Scheme Code: {scheme_code}\n"
                    f"Category: {s.get('schemeCategory')}\n"
                    f"Type: {s.get('schemeType')}\n"
                    f"Recent NAVs: {nav_summary}"
                )

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": "MFAPI",
                            "url": "https://api.mfapi.in"
                        }
                    )
                )

            # ---------- 3️⃣ AMFI OFFICIAL NAV ----------
            try:
                amfi_nav = "https://www.amfiindia.com/spages/NAVAll.txt"
                amfi_text = requests.get(amfi_nav, timeout=10).text
                lines = amfi_text.splitlines()[1:60]

                for line in lines:
                    parts = line.split(";")
                    if len(parts) > 5:
                        documents.append(
                            Document(
                                page_content=(
                                    f"Fund Name: {parts[3]}\n"
                                    f"NAV: {parts[4]}\n"
                                    f"Date: {parts[5]}"
                                ),
                                metadata={
                                    "source": "AMFI",
                                    "url": "https://www.amfiindia.com"
                                }
                            )
                        )
            except Exception:
                pass

            # ---------- 4️⃣ SEBI CONTEXT ----------
            documents.append(
                Document(
                    page_content=(
                        "SEBI regulates mutual funds in India, mandates risk disclosure, "
                        "expense ratio transparency, and investor protection norms."
                    ),
                    metadata={
                        "source": "SEBI",
                        "url": "https://www.sebi.gov.in"
                    }
                )
            )

            # ---------- 5️⃣ RBI CONTEXT ----------
            documents.append(
                Document(
                    page_content=(
                        "RBI monetary policy decisions affect interest rates and inflation, "
                        "which influence debt mutual fund performance and long-term investments."
                    ),
                    metadata={
                        "source": "RBI",
                        "url": "https://www.rbi.org.in"
                    }
                )
            )

            _VECTOR_DB = Chroma.from_documents(
                documents=documents,
                embedding=embeddings
            )

        except Exception:
            return {"retrieved_docs": []}

    # ---------- RETRIEVAL ----------
    retriever = _VECTOR_DB.as_retriever(search_kwargs={"k": 10})
    retrieved_docs = retriever.invoke(user_query)

    return {
        "retrieved_docs": retrieved_docs
    }