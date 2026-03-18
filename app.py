import streamlit as st
import json
import os

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

from rag_engine import (
    extract_text_from_pdf,
    extract_text_from_url,
    build_vectorstore,
    answer_question,
    summarize_documents
)

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocBot — Documentation Assistant",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
    .stButton button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── CHANGE 3: Shared constants — must match pipeline_watcher.py ───────────────
PIPELINE_COLLECTION = "docbot"
REGISTRY_FILE       = "processed_docs.json"
CHROMA_DIR          = ".chroma"


# ── CHANGE 1: Auto-load vectorstore built by pipeline ────────────────────────
def load_pipeline_vectorstore():
    """
    Reads the ChromaDB collection written by pipeline_watcher.py.
    Returns (vectorstore, chunk_count) or (None, 0) if not ready yet.

    WHY: App is the consumer. Pipeline is the producer.
         They share ChromaDB as the contract between them.
         Same as a BI tool reading from a data warehouse.
    """
    try:
        if os.path.exists(CHROMA_DIR):
            embeddings  = OpenAIEmbeddings()
            vectorstore = Chroma(
                collection_name=PIPELINE_COLLECTION,
                embedding_function=embeddings,
                persist_directory=CHROMA_DIR
            )
            count = vectorstore._collection.count()
            if count > 0:
                return vectorstore, count
    except Exception:
        pass
    return None, 0


# ── CHANGE 2: Read pipeline registry for status display ──────────────────────
def load_pipeline_registry() -> dict:
    """
    Reads processed_docs.json written by pipeline_watcher.py.
    Gives the app visibility into what the pipeline has ingested.
    WHY: Observability — always know what's in your database.
    """
    if os.path.exists(REGISTRY_FILE):
        with open(REGISTRY_FILE, "r") as f:
            return json.load(f)
    return {}


# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "vectorstore"     not in st.session_state: st.session_state.vectorstore     = None
if "loaded_docs"     not in st.session_state: st.session_state.loaded_docs     = []
if "doc_names"       not in st.session_state: st.session_state.doc_names       = []
if "chat_history"    not in st.session_state: st.session_state.chat_history    = []
if "pipeline_loaded" not in st.session_state: st.session_state.pipeline_loaded = False

# CHANGE 1: Auto-load on startup — if pipeline already ran, app is ready immediately
if not st.session_state.pipeline_loaded:
    vs, count = load_pipeline_vectorstore()
    if vs:
        st.session_state.vectorstore     = vs
        st.session_state.pipeline_loaded = True


# ── HEADER ────────────────────────────────────────────────────────────────────
st.title("📚 DocBot — Documentation Assistant")

if st.session_state.pipeline_loaded:
    st.success("⚡ Pipeline connected — documents loaded automatically")
else:
    st.markdown("Upload PDFs or paste a URL — or drop files into `docs/` for auto-ingestion.")

st.markdown("---")

left_col, right_col = st.columns([1, 2])


# ════════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN
# ════════════════════════════════════════════════════════════════════════════════
with left_col:

    # ── CHANGE 2: PIPELINE STATUS PANEL ──────────────────────────────────────
    registry = load_pipeline_registry()

    if registry:
        st.subheader("⚡ Pipeline Status")
        st.caption("Files auto-ingested by pipeline_watcher.py")

        for filename, info in registry.items():
            with st.expander(f"📄 {filename}"):
                st.caption(f"✅ Processed : {info.get('processed_at', 'unknown')}")
                st.caption(f"🔢 Chunks    : {info.get('chunks', 'unknown')}")
                st.caption(f"🔑 Hash      : {info.get('hash', 'unknown')[:12]}...")

        if st.button("🔄 Refresh Pipeline", use_container_width=True):
            vs, count = load_pipeline_vectorstore()
            if vs:
                st.session_state.vectorstore     = vs
                st.session_state.pipeline_loaded = True
                st.success(f"✅ Reloaded — {count} chunks available")
            st.rerun()

        st.markdown("---")

    else:
        st.info("💡 Run `python pipeline_watcher.py` and drop PDFs into `docs/` to auto-ingest.")
        st.markdown("---")

    # ── MANUAL UPLOAD ─────────────────────────────────────────────────────────
    st.subheader("📂 Manual Upload")
    st.caption("Alternatively upload directly here")

    uploaded_files = st.file_uploader(
        label="Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    url_input = st.text_input(
        label="Documentation or article URL",
        placeholder="https://docs.example.com"
    )

    if st.button("⚡ Load & Process", use_container_width=True):
        new_docs = []

        if uploaded_files:
            for pdf in uploaded_files:
                if pdf.name not in st.session_state.doc_names:
                    with st.spinner(f"Reading {pdf.name}..."):
                        try:
                            text = extract_text_from_pdf(pdf)
                            if text.strip():
                                new_docs.append({"text": text, "source": pdf.name})
                                st.session_state.doc_names.append(pdf.name)
                            else:
                                st.warning(f"⚠️ {pdf.name} has no readable text.")
                        except Exception as e:
                            st.error(f"❌ {str(e)}")

        if url_input and url_input not in st.session_state.doc_names:
            with st.spinner("Fetching URL..."):
                try:
                    text = extract_text_from_url(url_input)
                    if text.strip():
                        source_name = url_input.split("/")[2]
                        new_docs.append({"text": text, "source": source_name})
                        st.session_state.doc_names.append(url_input)
                    else:
                        st.warning("⚠️ Could not extract text.")
                except Exception as e:
                    st.error(f"❌ {str(e)}")

        if new_docs:
            st.session_state.loaded_docs.extend(new_docs)
            with st.spinner("Building vector database..."):
                try:
                    vectorstore, chunk_count = build_vectorstore(st.session_state.loaded_docs)
                    st.session_state.vectorstore  = vectorstore
                    st.session_state.chat_history = []
                    st.success(f"✅ {len(new_docs)} doc(s) — {chunk_count} chunks")
                except Exception as e:
                    st.error(f"❌ {str(e)}")
        elif not uploaded_files and not url_input:
            st.warning("Upload a PDF or paste a URL first.")
        else:
            st.info("Already loaded!")

    if st.session_state.doc_names:
        st.markdown("---")
        st.markdown("**📋 Manually Loaded**")
        for name in st.session_state.doc_names:
            display = name if len(name) < 40 else name[:37] + "..."
            st.markdown(f"✅ `{display}`")

        if st.button("🗑️ Clear Manual Docs", use_container_width=True):
            st.session_state.vectorstore  = None
            st.session_state.loaded_docs  = []
            st.session_state.doc_names    = []
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.markdown("**⚙️ How It Works**")
    st.markdown("""
**Auto (pipeline):**
1. 📁 Drop PDF into `docs/`
2. ⚙️ Pipeline ingests automatically
3. 💬 App loads it — ask away

**Manual:**
1. 📥 Upload PDF or URL here
2. ⚡ Click Load & Process
3. 💬 Ask away
    """)


# ════════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Q&A
# ════════════════════════════════════════════════════════════════════════════════
with right_col:
    st.subheader("💬 Ask DocBot")

    if not st.session_state.vectorstore:
        st.info("👈 Drop a PDF into docs/ (auto) or upload manually on the left.")
    else:
        st.markdown("**Quick Actions**")
        qcol1, qcol2, qcol3 = st.columns(3)

        with qcol1:
            if st.button("📋 Summarize Documents"):
                with st.spinner("Summarizing..."):
                    try:
                        if st.session_state.loaded_docs:
                            summary = summarize_documents(st.session_state.loaded_docs)
                        else:
                            summary = "Documents were loaded via the automated pipeline. Ask me anything about them directly."
                        st.session_state.chat_history.append({
                            "question": "📋 Summarize all documents",
                            "answer":   summary,
                            "sources":  []
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol2:
            if st.button("🗂️ What topics are covered?"):
                with st.spinner("Analyzing..."):
                    try:
                        result = answer_question(
                            st.session_state.vectorstore,
                            "What are the main topics and sections covered in these documents?"
                        )
                        st.session_state.chat_history.append({
                            "question": "🗂️ What topics are covered?",
                            "answer":   result["answer"],
                            "sources":  result["sources"]
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol3:
            if st.button("🚀 How do I get started?"):
                with st.spinner("Finding..."):
                    try:
                        result = answer_question(
                            st.session_state.vectorstore,
                            "How do I get started? What are the first steps?"
                        )
                        st.session_state.chat_history.append({
                            "question": "🚀 How do I get started?",
                            "answer":   result["answer"],
                            "sources":  result["sources"]
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        st.markdown("---")

        question = st.text_input(
            label="Ask anything about your documents",
            placeholder="e.g. How do I install this? What does X function do?",
            key="question_input"
        )

        if st.button("🔍 Ask DocBot", use_container_width=True) and question:
            with st.spinner("Searching and generating answer..."):
                try:
                    result = answer_question(st.session_state.vectorstore, question)
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer":   result["answer"],
                        "sources":  result["sources"]
                    })
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown("**📜 Conversation History**")
            for item in reversed(st.session_state.chat_history):
                with st.container():
                    st.markdown(f"**🙋 {item['question']}**")
                    st.success(item["answer"])
                    if item.get("sources"):
                        st.caption(f"📎 {' '.join([f'`{s}`' for s in item['sources']])}")
                    st.markdown("")

            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
