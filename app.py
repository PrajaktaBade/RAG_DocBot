import streamlit as st
from datetime import datetime
from rag_engine import (
    extract_text_from_pdf,
    extract_text_from_url,
    build_vectorstore,
    answer_question,
    summarize_documents,
    compare_chunking_strategies
)

st.set_page_config(page_title="DocBot — Documentation Assistant", page_icon="📚", layout="wide")

st.markdown("""
<style>
    .stButton button { width: 100%; }
</style>
""", unsafe_allow_html=True)

# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "vectorstore"    not in st.session_state: st.session_state.vectorstore    = None
if "loaded_docs"    not in st.session_state: st.session_state.loaded_docs    = []
if "doc_names"      not in st.session_state: st.session_state.doc_names      = []
if "doc_sources"    not in st.session_state: st.session_state.doc_sources    = []
if "chat_history"   not in st.session_state: st.session_state.chat_history   = []
if "active_filter"  not in st.session_state: st.session_state.active_filter  = None
if "chunk_strategy" not in st.session_state: st.session_state.chunk_strategy = "recursive"

st.title("📚 DocBot — Documentation Assistant")
st.markdown("Upload PDFs or paste a URL and ask anything about them.")
st.markdown("---")

left_col, right_col = st.columns([1, 2])

# ══════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN
# ══════════════════════════════════════════════════════════════════════════════
with left_col:
    st.subheader("📂 Load Documents")

    # ── CHUNKING STRATEGY ─────────────────────────────────────────────────────
    st.markdown("**✂️ Chunking Strategy**")
    strategy_options = {
        "🔵 Recursive (default)":            "recursive",
        "🟡 Fixed":                           "fixed",
        "🟢 Semantic (slower, best quality)": "semantic"
    }
    selected_label = st.selectbox(
        label="Choose how to split documents",
        options=list(strategy_options.keys()),
        help="Recursive: structure-aware | Fixed: character-based | Semantic: meaning-aware"
    )
    chosen_strategy = strategy_options[selected_label]

    descriptions = {
        "recursive": "ℹ️ Respects structure. Good for most documents.",
        "fixed":     "ℹ️ Splits at fixed character count. May cut sentences.",
        "semantic":  "ℹ️ Splits where meaning shifts. Best quality, slower."
    }
    st.caption(descriptions[chosen_strategy])

    if st.session_state.vectorstore and chosen_strategy != st.session_state.chunk_strategy:
        st.warning(f"⚠️ Strategy changed to **{chosen_strategy}**. Reload docs to rebuild DB.")

    st.markdown("---")

    # ── UPLOAD ────────────────────────────────────────────────────────────────
    st.markdown("**Option 1 — Upload PDFs**")
    uploaded_files = st.file_uploader("Choose PDF files", type=["pdf"], accept_multiple_files=True)

    st.markdown("**Option 2 — Paste a URL**")
    url_input = st.text_input("Documentation or article URL", placeholder="https://en.wikipedia.org/wiki/...")

    if st.button("⚡ Load & Process", use_container_width=True):
        new_docs = []

        if uploaded_files:
            for pdf in uploaded_files:
                if pdf.name not in st.session_state.doc_names:
                    with st.spinner(f"Reading {pdf.name}..."):
                        try:
                            text = extract_text_from_pdf(pdf)
                            if text.strip():
                                new_docs.append({"text": text, "source": pdf.name, "ingested_at": datetime.now().strftime("%Y-%m-%d")})
                                st.session_state.doc_names.append(pdf.name)
                                st.session_state.doc_sources.append(pdf.name)
                            else:
                                st.warning(f"⚠️ {pdf.name} has no readable text.")
                        except Exception as e:
                            st.error(f"❌ {pdf.name}: {str(e)}")

        if url_input and url_input not in st.session_state.doc_names:
            with st.spinner("Fetching URL..."):
                try:
                    text = extract_text_from_url(url_input)
                    if text.strip():
                        source_key = url_input.split("/")[2]
                        new_docs.append({"text": text, "source": source_key, "ingested_at": datetime.now().strftime("%Y-%m-%d")})
                        st.session_state.doc_names.append(url_input)
                        st.session_state.doc_sources.append(source_key)
                    else:
                        st.warning("⚠️ Could not extract text from URL.")
                except Exception as e:
                    st.error(f"❌ URL error: {str(e)}")

        rebuild_needed = new_docs or (chosen_strategy != st.session_state.chunk_strategy)

        if rebuild_needed and (new_docs or st.session_state.loaded_docs):
            if new_docs:
                st.session_state.loaded_docs.extend(new_docs)
            with st.spinner(f"Building DB with **{chosen_strategy}** chunking..."):
                try:
                    vectorstore, chunk_count = build_vectorstore(
                        st.session_state.loaded_docs,
                        chunk_strategy=chosen_strategy
                    )
                    st.session_state.vectorstore    = vectorstore
                    st.session_state.chunk_strategy = chosen_strategy
                    st.session_state.chat_history   = []
                    st.session_state.active_filter  = None
                    st.success(f"✅ Done! Strategy: **{chosen_strategy}** | Chunks: **{chunk_count}**")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        elif not uploaded_files and not url_input:
            st.warning("Please upload a PDF or paste a URL first.")
        else:
            st.info("Already loaded!")

    # ── LOADED DOCS + FILTER ──────────────────────────────────────────────────
    if st.session_state.doc_names:
        st.markdown("---")
        st.markdown("**📋 Loaded Documents**")
        for name in st.session_state.doc_names:
            display = name if len(name) < 40 else name[:37] + "..."
            st.markdown(f"✅ `{display}`")
        if st.session_state.chunk_strategy:
            st.caption(f"🔧 Active strategy: **{st.session_state.chunk_strategy}**")

        # ── METADATA FILTER ───────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("**🔍 Filter Search By Document**")
        filter_options = ["🔎 All Documents"] + st.session_state.doc_sources
        selected_filter = st.selectbox("Search within", options=filter_options)

        if selected_filter == "🔎 All Documents":
            st.session_state.active_filter = None
            st.caption("📡 Searching **all documents**")
        else:
            st.session_state.active_filter = {"source": selected_filter}
            st.caption(f"⚡ Filtering to: **{selected_filter}** only")

        st.markdown("---")

        # ── COMPARE EXPERIMENT ────────────────────────────────────────────────
        st.markdown("**🧪 Compare Chunking Strategies**")
        if st.button("📊 Compare All 3 Strategies", use_container_width=True):
            with st.spinner("Running all 3 strategies..."):
                try:
                    results = compare_chunking_strategies(st.session_state.loaded_docs)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("🟡 Fixed",     results["fixed"]["count"],     "chunks")
                    c2.metric("🔵 Recursive", results["recursive"]["count"], "chunks")
                    c3.metric("🟢 Semantic",  results["semantic"]["count"],  "chunks")
                    for s, d in results.items():
                        with st.expander(f"Sample — {s}"):
                            st.text(d["sample"][:400])
                except Exception as e:
                    st.error(f"❌ {str(e)}")

        st.markdown("---")
        if st.button("🗑️ Clear All Documents", use_container_width=True):
            st.session_state.vectorstore    = None
            st.session_state.loaded_docs    = []
            st.session_state.doc_names      = []
            st.session_state.doc_sources    = []
            st.session_state.chat_history   = []
            st.session_state.active_filter  = None
            st.session_state.chunk_strategy = "recursive"
            st.rerun()

    st.markdown("---")
    st.markdown("**⚙️ How It Works**")
    st.markdown("""
1. 📥 **Load** — PDFs or URLs → text
2. ✂️ **Chunk** — Split by chosen strategy
3. 🏷️ **Tag** — source, type, date metadata
4. 🔢 **Embed** — chunk → vector (OpenAI)
5. 💾 **Store** — ChromaDB locally
6. 🔍 **Filter** — narrow to one doc
7. 🤖 **Answer** — GPT-4o-mini responds
    """)


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN
# ══════════════════════════════════════════════════════════════════════════════
with right_col:
    st.subheader("💬 Ask DocBot")

    if not st.session_state.vectorstore:
        st.info("👈 Load at least one document on the left to get started.")
    else:
        if st.session_state.active_filter:
            st.info(f"🔍 Filter active — searching: **{st.session_state.active_filter.get('source')}**")
        else:
            st.success("📡 Searching across **all documents**")

        st.markdown("---")
        st.markdown("**Quick Actions**")
        qcol1, qcol2, qcol3 = st.columns(3)

        with qcol1:
            if st.button("📋 Summarize Documents"):
                with st.spinner("Summarizing..."):
                    try:
                        summary = summarize_documents(st.session_state.loaded_docs)
                        st.session_state.chat_history.append({"question": "📋 Summarize all documents", "answer": summary, "sources": [], "filtered": False})
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol2:
            if st.button("🗂️ What topics are covered?"):
                with st.spinner("Analyzing..."):
                    try:
                        result = answer_question(st.session_state.vectorstore, "What are the main topics covered?", filters=st.session_state.active_filter)
                        st.session_state.chat_history.append({"question": "🗂️ What topics are covered?", "answer": result["answer"], "sources": result["sources"], "filtered": result["filtered"]})
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol3:
            if st.button("🚀 How do I get started?"):
                with st.spinner("Finding info..."):
                    try:
                        result = answer_question(st.session_state.vectorstore, "How do I get started?", filters=st.session_state.active_filter)
                        st.session_state.chat_history.append({"question": "🚀 How do I get started?", "answer": result["answer"], "sources": result["sources"], "filtered": result["filtered"]})
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        st.markdown("---")

        question = st.text_input("Ask anything about your documents", placeholder="e.g. How do I install this?", key="question_input")

        if st.button("🔍 Ask DocBot", use_container_width=True) and question:
            with st.spinner("Searching and generating answer..."):
                try:
                    result = answer_question(st.session_state.vectorstore, question, filters=st.session_state.active_filter)
                    st.session_state.chat_history.append({"question": question, "answer": result["answer"], "sources": result["sources"], "filtered": result["filtered"]})
                except Exception as e:
                    st.error(f"❌ {str(e)}")

        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown("**📜 Conversation History**")
            for item in reversed(st.session_state.chat_history):
                with st.container():
                    st.markdown(f"**🙋 {item['question']}**")
                    st.success(item["answer"])
                    meta_parts = []
                    if item.get("sources"):
                        meta_parts.append(f"📎 Sources: {' '.join([f'`{s}`' for s in item['sources']])}")
                    if item.get("filtered"):
                        meta_parts.append("🔍 *filtered search*")
                    if meta_parts:
                        st.caption("  |  ".join(meta_parts))
                    st.markdown("")

            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
