import streamlit as st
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

# ── CUSTOM STYLES ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .source-tag {
        background-color: #1e3a5f;
        color: #93c5fd;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 12px;
        margin-right: 6px;
    }
    .stButton button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE ─────────────────────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "loaded_docs" not in st.session_state:
    st.session_state.loaded_docs = []       # list of {"text": ..., "source": ...}
if "doc_names" not in st.session_state:
    st.session_state.doc_names = []         # just the names for display
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ── HEADER ────────────────────────────────────────────────────────────────────
st.title("📚 DocBot — Documentation Assistant")
st.markdown("Upload PDFs or paste a documentation URL and ask anything about them.")
st.markdown("---")


# ── LAYOUT: Two columns ───────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 2])


# ════════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Document Loading
# ════════════════════════════════════════════════════════════════════════════════
with left_col:
    st.subheader("📂 Load Documents")

    # ── PDF UPLOAD ────────────────────────────────────────────────────────────
    st.markdown("**Option 1 — Upload PDFs**")
    uploaded_files = st.file_uploader(
        label="Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload multiple PDFs at once"
    )

    st.markdown("**Option 2 — Paste a URL**")
    url_input = st.text_input(
        label="Documentation or article URL",
        placeholder="https://docs.example.com/getting-started"
    )

    if st.button("⚡ Load & Process", use_container_width=True):
        new_docs = []

        # Process uploaded PDFs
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
                                st.warning(f"⚠️ {pdf.name} appears to have no readable text.")
                        except Exception as e:
                            st.error(f"❌ Error reading {pdf.name}: {str(e)}")

        # Process URL
        if url_input and url_input not in st.session_state.doc_names:
            with st.spinner(f"Fetching content from URL..."):
                try:
                    text = extract_text_from_url(url_input)
                    if text.strip():
                        # Use the domain as the source name
                        source_name = url_input.split("/")[2]
                        new_docs.append({"text": text, "source": source_name})
                        st.session_state.doc_names.append(url_input)
                    else:
                        st.warning("⚠️ Could not extract text from that URL.")
                except Exception as e:
                    st.error(f"❌ Error fetching URL: {str(e)}")

        # Build / rebuild vector database if we have new docs
        if new_docs:
            st.session_state.loaded_docs.extend(new_docs)

            with st.spinner("Building vector database from all documents..."):
                try:
                    vectorstore, chunk_count = build_vectorstore(st.session_state.loaded_docs)
                    st.session_state.vectorstore = vectorstore
                    st.session_state.chat_history = []  # reset chat for new docs
                    st.success(
                        f"✅ {len(new_docs)} document(s) added!\n\n"
                        f"Total chunks in database: {chunk_count}"
                    )
                except Exception as e:
                    st.error(f"❌ Error building vector database: {str(e)}")
        elif not uploaded_files and not url_input:
            st.warning("Please upload a PDF or paste a URL first.")
        else:
            st.info("These documents are already loaded!")

    # ── LOADED DOCUMENTS LIST ─────────────────────────────────────────────────
    if st.session_state.doc_names:
        st.markdown("---")
        st.markdown("**📋 Loaded Documents**")
        for name in st.session_state.doc_names:
            # Shorten long URLs for display
            display_name = name if len(name) < 40 else name[:37] + "..."
            st.markdown(f"✅ `{display_name}`")

        # Clear all button
        if st.button("🗑️ Clear All Documents", use_container_width=True):
            st.session_state.vectorstore = None
            st.session_state.loaded_docs = []
            st.session_state.doc_names = []
            st.session_state.chat_history = []
            st.rerun()

    # ── SIDEBAR INFO ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("**⚙️ How It Works**")
    st.markdown("""
1. 📥 **Load** — PDFs or URLs are read into text
2. ✂️ **Chunk** — Split into 1000-char pieces
3. 🔢 **Embed** — Each chunk → vector (OpenAI)
4. 💾 **Store** — Saved in ChromaDB locally
5. 🔍 **Search** — Cosine similarity on your question
6. 🤖 **Answer** — GPT-4o-mini generates response
    """)


# ════════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Q&A Interface
# ════════════════════════════════════════════════════════════════════════════════
with right_col:
    st.subheader("💬 Ask DocBot")

    if not st.session_state.vectorstore:
        st.info("👈 Load at least one document or URL on the left to get started.")

    else:
        # ── QUICK ACTION BUTTONS ──────────────────────────────────────────────
        st.markdown("**Quick Actions**")
        qcol1, qcol2, qcol3 = st.columns(3)

        with qcol1:
            if st.button("📋 Summarize Documents"):
                with st.spinner("Summarizing all loaded documents..."):
                    try:
                        summary = summarize_documents(st.session_state.loaded_docs)
                        st.session_state.chat_history.append({
                            "question": "📋 Summarize all documents",
                            "answer": summary,
                            "sources": []
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol2:
            if st.button("🗂️ What topics are covered?"):
                with st.spinner("Analyzing topics..."):
                    try:
                        result = answer_question(
                            st.session_state.vectorstore,
                            "What are the main topics and sections covered in these documents? Give a structured overview."
                        )
                        st.session_state.chat_history.append({
                            "question": "🗂️ What topics are covered?",
                            "answer": result["answer"],
                            "sources": result["sources"]
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        with qcol3:
            if st.button("🚀 How do I get started?"):
                with st.spinner("Finding getting started info..."):
                    try:
                        result = answer_question(
                            st.session_state.vectorstore,
                            "How do I get started? What are the first steps or installation instructions?"
                        )
                        st.session_state.chat_history.append({
                            "question": "🚀 How do I get started?",
                            "answer": result["answer"],
                            "sources": result["sources"]
                        })
                    except Exception as e:
                        st.error(f"❌ {str(e)}")

        st.markdown("---")

        # ── QUESTION INPUT ────────────────────────────────────────────────────
        question = st.text_input(
            label="Ask anything about your documents",
            placeholder="e.g. How do I install this? What does X function do? What are the requirements?",
            key="question_input"
        )

        if st.button("🔍 Ask DocBot", use_container_width=True) and question:
            with st.spinner("Searching documents and generating answer..."):
                try:
                    result = answer_question(st.session_state.vectorstore, question)
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": result["answer"],
                        "sources": result["sources"]
                    })
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

        # ── CHAT HISTORY ──────────────────────────────────────────────────────
        if st.session_state.chat_history:
            st.markdown("---")
            st.markdown("**📜 Conversation History**")

            for item in reversed(st.session_state.chat_history):
                with st.container():
                    # Question
                    st.markdown(f"**🙋 {item['question']}**")

                    # Answer
                    st.success(item["answer"])

                    # Sources
                    if item.get("sources"):
                        sources_text = " ".join(
                            [f"`{s}`" for s in item["sources"]]
                        )
                        st.caption(f"📎 Sources: {sources_text}")

                    st.markdown("")

            # Clear chat button
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
