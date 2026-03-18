# ═══════════════════════════════════════════════════════════════════════════════
# rag_engine.py — Week 1 Complete Upgrade
# ═══════════════════════════════════════════════════════════════════════════════
#
# SUMMARY OF ALL CHANGES FROM YOUR ORIGINAL:
#
#  CHANGE 1 — Imports         : Added chunking, hybrid search, reranking libs
#  CHANGE 2 — extract_url()   : Smarter content extraction (finds main body)
#  CHANGE 3 — get_chunker()   : NEW function — all 3 chunking strategies
#  CHANGE 4 — build_vectorstore() : chunk_strategy param + richer metadata
#  CHANGE 5 — answer_question()   : filters + hybrid + reranker params
#  CHANGE 6 — compare_chunking_strategies() : NEW learning/experiment function
#
# ═══════════════════════════════════════════════════════════════════════════════

from dotenv import load_dotenv
import os
from datetime import datetime

# PDF reading (unchanged)
from pypdf import PdfReader

# URL reading (unchanged)
import requests
from bs4 import BeautifulSoup

# ── CHANGE 1: Chunking imports ────────────────────────────────────────────────
# BEFORE: from langchain_text_splitters import RecursiveCharacterTextSplitter
# AFTER:  All 3 strategies imported
# WHY:    Day 1 — support fixed / recursive / semantic chunking
from langchain_text_splitters import (
    CharacterTextSplitter,           # Day 1: fixed chunking
    RecursiveCharacterTextSplitter   # Day 1: recursive (your original)
)
from langchain_experimental.text_splitter import SemanticChunker  # Day 1: semantic

# LangChain — embeddings + LLM (unchanged)
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# LangChain — vector database (unchanged)
from langchain_community.vectorstores import Chroma

# ── CHANGE 1: Hybrid search imports ──────────────────────────────────────────
# BEFORE: nothing
# AFTER:  BM25Retriever + EnsembleRetriever
# WHY:    Day 3 — combine keyword search (BM25) + semantic search (vector)
#         Vector search misses exact terms, BM25 misses meaning — hybrid wins both
from langchain_community.retrievers import BM25Retriever

# ── CHANGE 1: Reranking import ────────────────────────────────────────────────
# BEFORE: nothing
# AFTER:  CrossEncoder from sentence_transformers
# WHY:    Day 4 — retrieve 20 chunks broadly, rerank to top 5 precisely
#         Bi-encoder (retrieval) is fast but approximate
#         Cross-encoder (reranking) reads question+chunk together — more accurate
from sentence_transformers import CrossEncoder

# LangChain — chain components (unchanged)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

load_dotenv()

# ── DAY 3: Langfuse observability import ─────────────────────────────────────
# BEFORE: nothing — every query was a black box
# AFTER:  Langfuse CallbackHandler hooks into LangChain automatically
# WHY:    Every LLM call, retrieval step, token count, and latency
#         gets recorded in your Langfuse dashboard — zero extra effort
# HOW:    LangChain has a "callbacks" system — hooks that fire at each step
#         Langfuse provides a handler that listens to those hooks
#         You pass it to chain.invoke() — Langfuse does the rest
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler


def get_langfuse_handler():
    """
    Creates a Langfuse CallbackHandler for tracing.
    Returns None if Langfuse keys are not set — so app still works without it.

    WHY: You don't want the app to crash if Langfuse isn't configured.
         Same as how a pipeline should handle missing monitoring gracefully.
    """
    pub  = os.getenv("LANGFUSE_PUBLIC_KEY")
    sec  = os.getenv("LANGFUSE_SECRET_KEY")
    host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

    if pub and sec:
        return LangfuseCallbackHandler()
    return None


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 1: Extract text from PDF
# STATUS: UNCHANGED from your original
# ─────────────────────────────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_file) -> str:
    """
    Reads an uploaded PDF file and extracts all text from every page.
    pdf_file is the file object from Streamlit's file_uploader.
    """
    reader = PdfReader(pdf_file)
    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n[Page {i+1}]\n{page_text}"
    return text


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 2: Extract text from URL
# CHANGE 2: Added smart main content detection
# BEFORE:   soup.get_text() on entire page — grabbed nav, footer, sidebar too
# AFTER:    Tries to find main article body first using common CSS selectors
# WHY:      Spark docs, ReadTheDocs, GitHub all wrap content in specific tags
#           Grabbing everything = noisy chunks = worse answers
# ─────────────────────────────────────────────────────────────────────────────
def extract_text_from_url(url: str) -> str:
    """
    Fetches a web page and extracts clean readable text.
    Smarter than original — finds main content area before extracting.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DocBot/1.0)"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # CHANGE 2: Try specific content containers before falling back to body
    # Each selector targets a common documentation/blog framework
    main_content = (
        soup.find("main") or
        soup.find("article") or
        soup.find(id="content") or
        soup.find(id="main-content") or
        soup.find(class_="content") or
        soup.find(class_="markdown-body") or   # GitHub pages
        soup.find(class_="rst-content") or     # ReadTheDocs
        soup.find(class_="document") or        # Sphinx (Spark, Python docs)
        soup.body                               # fallback — same as original
    )

    text = main_content.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CHANGE 3: NEW FUNCTION — get_chunker()
# BEFORE: RecursiveCharacterTextSplitter was hardcoded inside build_vectorstore
# AFTER:  Separate function that returns correct splitter by strategy name
# WHY:    Day 1 — centralises chunking logic, easy to switch strategies
#         build_vectorstore just calls get_chunker(strategy) — clean separation
# ─────────────────────────────────────────────────────────────────────────────
def get_chunker(strategy: str, embeddings=None):
    """
    Returns the correct text splitter for the chosen strategy.

    "fixed"     → CharacterTextSplitter(size=500, overlap=0)
                  Splits every 500 chars regardless of content
                  Fastest — but cuts sentences mid-way
                  Best for: uniform short content, quick tests

    "recursive" → RecursiveCharacterTextSplitter(size=1000, overlap=200)
                  Tries paragraph → line → sentence → word order
                  Respects structure but not meaning
                  Best for: most docs, code docs, articles (your original)

    "semantic"  → SemanticChunker using OpenAI embeddings
                  Embeds sentences, splits where cosine distance spikes
                  Slowest — but chunks respect actual meaning shifts
                  Best for: research papers, legal docs, long narratives
    """
    if strategy == "fixed":
        return CharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=0,
            separator="\n"
        )

    elif strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

    elif strategy == "semantic":
        if embeddings is None:
            embeddings = OpenAIEmbeddings()
        return SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile"
            # percentile = splits at top X% of meaning shifts
            # alternatives: "standard_deviation", "interquartile"
        )

    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            "Choose from: 'fixed', 'recursive', 'semantic'"
        )


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 3: Build vector database
#
# CHANGE 4a: Added chunk_strategy parameter
#   BEFORE: def build_vectorstore(documents, collection_name)
#   AFTER:  def build_vectorstore(documents, collection_name, chunk_strategy)
#   WHY:    UI can now pass "fixed"/"recursive"/"semantic" — no code change needed
#
# CHANGE 4b: Richer metadata per chunk
#   BEFORE: metadata={"source": doc["source"]}
#   AFTER:  metadata={"source", "doc_type", "ingested_at", "chunk_strategy"}
#   WHY:    Day 2 — metadata enables filtering before search
#           doc_type → filter PDFs vs URLs separately
#           ingested_at → know when doc was loaded, track freshness
#           chunk_strategy → know which strategy produced each chunk
#
# CHANGE 4c: embeddings created before chunking
#   BEFORE: embeddings created after splitting
#   AFTER:  embeddings created first, passed to get_chunker
#   WHY:    SemanticChunker needs embeddings to split — must exist first
# ─────────────────────────────────────────────────────────────────────────────
def build_vectorstore(
    documents: list[dict],
    collection_name: str = "docbot",
    chunk_strategy: str = "recursive"   # CHANGE 4a — default keeps original behaviour
) -> object:
    """
    Chunks, tags with metadata, embeds, and stores documents in ChromaDB.

    documents format:
        [{"text": "...", "source": "file.pdf", "ingested_at": "2024-01-01"}, ...]

    chunk_strategy: "fixed" | "recursive" | "semantic"
    """

    # CHANGE 4b: Richer metadata — original only had {"source": ...}
    all_docs = []
    for doc in documents:
        source = doc["source"]

        # Auto-detect doc type from source name
        if source.endswith(".pdf"):
            doc_type = "pdf"
        elif "." in source and not source.startswith("/"):
            doc_type = "url"
        else:
            doc_type = "general"

        all_docs.append(
            Document(
                page_content=doc["text"],
                metadata={
                    "source":         source,           # for filtering by document
                    "doc_type":       doc_type,         # for filtering by type
                    "ingested_at":    doc.get("ingested_at", datetime.now().strftime("%Y-%m-%d")),
                    "chunk_strategy": chunk_strategy    # for experiment tracking
                }
            )
        )

    # CHANGE 4c: Create embeddings BEFORE chunking so SemanticChunker can use them
    # Original created embeddings after split — would fail for semantic strategy
    embeddings = OpenAIEmbeddings()

    # CHANGE 4a: Route to correct chunker instead of hardcoding Recursive
    splitter = get_chunker(strategy=chunk_strategy, embeddings=embeddings)
    chunks = splitter.split_documents(all_docs)

    # CHANGE DAY2-FIX: Add to existing collection instead of wiping it
    #
    # BEFORE (broken):
    #   Chroma.from_documents() wipes the entire collection on every call.
    #   Pipeline writes to "docbot" → app uploads → from_documents() wipes "docbot"
    #   → only the new upload survives. Pipeline runs again → wipes again.
    #   They keep overwriting each other in a loop.
    #
    # AFTER (fixed):
    #   Connect to existing collection (or create empty one if first run)
    #   Then ADD new chunks on top of what is already there.
    #   Pipeline docs + app uploads coexist. Nothing is deleted unless you clear it.
    #
    # DATA ENGINEERING PARALLEL:
    #   BEFORE = DROP TABLE then CREATE TABLE on every run (full refresh)
    #   AFTER  = INSERT INTO existing table (incremental append)
    #   Same principle as incremental loads vs full refreshes in a data warehouse.

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=".chroma"
    )
    vectorstore.add_documents(chunks)

    return vectorstore, len(chunks)


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 4: Answer a question
#
# CHANGE 5a: Added new parameters
#   BEFORE: def answer_question(vectorstore, question)
#   AFTER:  def answer_question(vectorstore, question, filters,
#                               use_hybrid, use_reranker, all_chunks)
#   WHY:    Each param enables one Day upgrade without breaking existing code
#
# CHANGE 5b: Three retrieval modes
#   BEFORE: retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
#   AFTER:  mode 1 = filtered vector (Day 2)
#           mode 2 = hybrid BM25+vector (Day 3)
#           mode 3 = plain vector (original, default)
#   WHY:    UI toggles control which mode is active
#
# CHANGE 5c: Reranking block
#   BEFORE: nothing — retrieval result went straight to LLM
#   AFTER:  if use_reranker: CrossEncoder scores all chunks, keeps top 5
#   WHY:    Day 4 — similarity ≠ relevance
#           Retrieval finds chunks that LOOK similar to question
#           Reranker finds chunks that actually ANSWER the question
#           Pattern: cast wide net (k=20) → precise filter (top 5) → LLM
#
# CHANGE 5d: Chain uses pre-fetched context
#   BEFORE: chain used retriever directly inside the pipe
#   AFTER:  context fetched first, passed directly to chain
#   WHY:    Reranker must modify docs between retrieval and LLM
#           Can't do that inside a pipe — need to intercept
# ─────────────────────────────────────────────────────────────────────────────
def answer_question(
    vectorstore,
    question: str,
    filters: dict = None,          # Day 2: {"source": "x"} or None
    use_hybrid: bool = False,       # Day 3: BM25 + vector
    use_reranker: bool = False,     # Day 4: cross-encoder rerank
    all_chunks: list = None,        # Day 3: BM25 needs all chunks
    session_id: str = None          # DAY 3: Langfuse session ID for grouping traces
) -> dict:
    """
    RAG pipeline with Week 1 + Day 3 (Langfuse) upgrades.

    Default behaviour (all False/None) = identical to your original.

    filters:      {"source": "docs.python.org"} → only search that doc
    use_hybrid:   True → BM25 + vector, False → vector only
    use_reranker: True → retrieve 20, rerank to top 5
    all_chunks:   list of Document objects, required when use_hybrid=True
    session_id:   groups multiple queries into one session in Langfuse UI
    """

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # DAY 3: Create Langfuse handler for this query
    # WHY: Each call to answer_question creates a fresh handler
    #      This ensures each query gets its own trace in Langfuse
    #      Think of it as one row in your monitoring table per query
    langfuse_handler = get_langfuse_handler()

    # CHANGE 5b: Retrieve more when reranking — wider net, then precise filter
    # Original always retrieved k=4 directly
    k = 20 if use_reranker else 4

    # CHANGE 5b: Three retrieval modes
    if use_hybrid and all_chunks:
        # ── Day 3: Hybrid Search ──────────────────────────────────────────────
        # BM25 = keyword search — great for exact terms, names, codes
        # Vector = semantic search — great for meaning and context
        # EnsembleRetriever merges rankings using Reciprocal Rank Fusion
        # weights=[0.5, 0.5] = equal — tune to 0.6/0.4 for your data type
        bm25_retriever = BM25Retriever.from_documents(all_chunks)
        bm25_retriever.k = k

        vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})

        # Manual hybrid merge — no EnsembleRetriever needed
        bm25_docs   = bm25_retriever.invoke(question)
        vector_docs = vector_retriever.invoke(question)

        seen = set()
        source_docs = []
        for doc in vector_docs + bm25_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                source_docs.append(doc)
        source_docs = source_docs[:k]
        

    else:
        # ── Day 2: Vector search with optional metadata filter ────────────────
        # filters=None → searches all chunks (original behaviour)
        # filters set → ChromaDB applies filter BEFORE similarity search
        # This is partition pruning for RAG
        search_kwargs = {"k": k}
        if filters:
            search_kwargs["filter"] = filters
        retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    # Retrieve chunks
    # Retrieve chunks (only if not already retrieved by hybrid block above)
    if not (use_hybrid and all_chunks):
        source_docs = retriever.invoke(question)

    # CHANGE 5c: Reranking block
    # Original: no reranking — whatever retrieval returned went to LLM
    # Now: CrossEncoder reads (question + chunk) as a PAIR
    #      Much more accurate than separate embeddings
    #      Scores each chunk, sorts descending, keeps top 5
    if use_reranker and source_docs:
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [[question, doc.page_content] for doc in source_docs]
        scores = model.predict(pairs)

        # Sort by relevance score, highest first, keep top 5
        scored_docs = sorted(
            zip(scores, source_docs),
            key=lambda x: x[0],
            reverse=True
        )
        source_docs = [doc for _, doc in scored_docs[:5]]

    # CHANGE 5d: Format context from pre-fetched source_docs
    # Original used retriever inside the chain pipe directly
    # Now we intercept docs so reranker can modify them first
    context = "\n\n".join(
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in source_docs
    )

    # Prompt unchanged from your original
    prompt = ChatPromptTemplate.from_template("""
You are DocBot, a helpful documentation assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."
Be clear, concise, and helpful.

Context:
{context}

Question: {question}

Answer:""")

    # CHANGE 5d: Chain receives pre-built context dict, not a retriever
    chain = prompt | llm | StrOutputParser()

    # DAY 3: Pass Langfuse handler as callback to the chain
    # WHY: This single line is all Langfuse needs to capture:
    #      - The full prompt sent to the LLM
    #      - The model used (gpt-4o-mini)
    #      - Tokens used (input + output)
    #      - Cost in USD
    #      - Latency in milliseconds
    #      - The answer returned
    # It hooks into LangChain's callback system automatically
    # You don't need to log anything manually
    invoke_config = {}
    if langfuse_handler:
        invoke_config = {"callbacks": [langfuse_handler]}
        if session_id:
            langfuse_handler.session_id = session_id

    answer = chain.invoke({"context": context, "question": question}, config=invoke_config)

    sources = list(set([doc.metadata.get("source", "Unknown") for doc in source_docs]))

    return {
        "answer":      answer,
        "sources":     sources,
        "filtered":    filters is not None,
        "hybrid":      use_hybrid,
        "reranked":    use_reranker,
        "chunks_used": len(source_docs)
    }


# ─────────────────────────────────────────────────────────────────────────────
# FUNCTION 5: Summarize documents
# STATUS: UNCHANGED from your original
# ─────────────────────────────────────────────────────────────────────────────
def summarize_documents(documents: list[dict]) -> str:
    """
    Takes first 2000 words of each doc and generates a summary.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    langfuse_handler = get_langfuse_handler()

    combined = ""
    for doc in documents:
        words = doc["text"].split()[:2000]
        combined += f"\n\n--- Document: {doc['source']} ---\n"
        combined += " ".join(words)

    prompt = f"""You are summarizing documentation files.
For the documents below, provide:
1. A brief overview of what each document covers (1-2 sentences each)
2. The main topics across all documents
3. What kind of questions these documents can answer
Documents:
{combined}
"""
    # DAY 3: Track summarization calls in Langfuse too
    invoke_config = {"callbacks": [langfuse_handler]} if langfuse_handler else {}
    response = llm.invoke(prompt, config=invoke_config)
    return response.content


# ─────────────────────────────────────────────────────────────────────────────
# CHANGE 6: NEW FUNCTION — compare_chunking_strategies()
# BEFORE: nothing
# AFTER:  Runs all 3 strategies, returns counts + samples
# WHY:    Learning tool for Day 1 — see how differently each strategy
#         splits the same document without rebuilding the whole DB
#         Called by the Compare button in app.py
# ─────────────────────────────────────────────────────────────────────────────
def compare_chunking_strategies(documents: list[dict]) -> dict:
    """
    Runs all 3 chunking strategies on your loaded documents.
    Returns chunk count + first sample chunk for each strategy.

    Use this to understand how strategy choice affects your data
    before committing to rebuilding the full vector database.
    """
    embeddings = OpenAIEmbeddings()
    results = {}

    all_docs = [
        Document(
            page_content=doc["text"],
            metadata={"source": doc["source"]}
        )
        for doc in documents
    ]

    for strategy in ["fixed", "recursive", "semantic"]:
        splitter = get_chunker(strategy=strategy, embeddings=embeddings)
        chunks = splitter.split_documents(all_docs)
        results[strategy] = {
            "count":  len(chunks),
            "sample": chunks[0].page_content if chunks else "No chunks generated"
        }

    return results
