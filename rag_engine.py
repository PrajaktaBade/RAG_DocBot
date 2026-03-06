# ── IMPORTS ──────────────────────────────────────────────────────────────────

from dotenv import load_dotenv
import os
from datetime import datetime

# PDF reading
from pypdf import PdfReader

# URL/web page reading
import requests
from bs4 import BeautifulSoup

# LangChain — chunking (all 3 strategies)
from langchain_text_splitters import (
    CharacterTextSplitter,              # Strategy 1: Fixed
    RecursiveCharacterTextSplitter      # Strategy 2: Recursive
)
from langchain_experimental.text_splitter import SemanticChunker  # Strategy 3: Semantic

# LangChain — embeddings + LLM
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# LangChain — vector database
from langchain_community.vectorstores import Chroma

# LangChain — modern chain components
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document


# ── LOAD API KEY ──────────────────────────────────────────────────────────────
load_dotenv()


# ── FUNCTION 1: Extract text from a PDF file ─────────────────────────────────
def extract_text_from_pdf(pdf_file) -> str:
    reader = PdfReader(pdf_file)
    text = ""
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:
            text += f"\n[Page {i+1}]\n{page_text}"
    return text


# ── FUNCTION 2: Extract text from a URL ──────────────────────────────────────
def extract_text_from_url(url: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DocBot/1.0)"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main_content = (
        soup.find("main") or
        soup.find("article") or
        soup.find(id="content") or
        soup.find(id="main-content") or
        soup.find(class_="content") or
        soup.find(class_="markdown-body") or
        soup.find(class_="rst-content") or
        soup.find(class_="document") or
        soup.body
    )

    text = main_content.get_text(separator="\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


# ── CHUNKING STRATEGIES ───────────────────────────────────────────────────────
def get_chunker(strategy: str, embeddings=None):
    """
    Returns the correct text splitter based on chosen strategy.

    strategy options:
        "fixed"     — Splits every N characters no matter what
                      Fast but dumb. Often cuts sentences mid-way.
                      Good for: simple/uniform content, quick tests

        "recursive" — Tries paragraph → line → sentence → word in order
                      Respects document structure. DocBot default.
                      Good for: most documents, code docs, articles

        "semantic"  — Uses embeddings to detect where meaning shifts
                      Splits where topics change, not where chars run out
                      Good for: research papers, legal docs, long articles
                      Note: slower — makes extra OpenAI embedding calls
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
        )
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose: 'fixed', 'recursive', 'semantic'")


# ── FUNCTION 3: Build vector database ────────────────────────────────────────
def build_vectorstore(
    documents: list[dict],
    collection_name: str = "docbot",
    chunk_strategy: str = "recursive"
) -> object:
    """
    Chunks documents using chosen strategy, embeds with metadata, stores in ChromaDB.

    chunk_strategy: "fixed" | "recursive" | "semantic"

    Metadata per chunk:
        source         — filename or domain (used for filtering)
        doc_type       — "pdf" or "url" (auto-detected)
        ingested_at    — date loaded
        chunk_strategy — which strategy produced this chunk
    """
    all_docs = []
    for doc in documents:
        source = doc["source"]
        if source.endswith(".pdf"):
            doc_type = "pdf"
        elif source.startswith("http") or "." in source:
            doc_type = "url"
        else:
            doc_type = "general"

        all_docs.append(
            Document(
                page_content=doc["text"],
                metadata={
                    "source":         source,
                    "doc_type":       doc_type,
                    "ingested_at":    doc.get("ingested_at", datetime.now().strftime("%Y-%m-%d")),
                    "chunk_strategy": chunk_strategy
                }
            )
        )

    embeddings = OpenAIEmbeddings()
    splitter = get_chunker(strategy=chunk_strategy, embeddings=embeddings)
    chunks = splitter.split_documents(all_docs)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=".chroma",
        collection_name=collection_name
    )

    return vectorstore, len(chunks)


# ── FUNCTION 4: Answer a question using RAG ──────────────────────────────────
def answer_question(
    vectorstore,
    question: str,
    filters: dict = None
) -> dict:
    """
    RAG pipeline with optional metadata filter.

    filters examples:
        {"source": "en.wikipedia.org"}  — search only Wikipedia chunks
        {"doc_type": "pdf"}             — search only PDF chunks
        None                            — search all chunks (default)
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    search_kwargs = {"k": 4}
    if filters:
        search_kwargs["filter"] = filters

    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    prompt = ChatPromptTemplate.from_template("""
You are DocBot, a helpful documentation assistant.
Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I couldn't find that in the uploaded documents."
Be clear, concise, and helpful.

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        return "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
            for doc in docs
        )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(question)
    source_docs = retriever.invoke(question)
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in source_docs]))

    return {
        "answer":   answer,
        "sources":  sources,
        "filtered": filters is not None
    }


# ── FUNCTION 5: Summarize documents ──────────────────────────────────────────
def summarize_documents(documents: list[dict]) -> str:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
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
    response = llm.invoke(prompt)
    return response.content


# ── FUNCTION 6: Compare all chunking strategies (experiment) ─────────────────
def compare_chunking_strategies(documents: list[dict]) -> dict:
    """
    Runs all 3 strategies on your docs.
    Returns chunk counts + sample so you can compare visually.
    """
    embeddings = OpenAIEmbeddings()
    results = {}
    all_docs = [
        Document(page_content=doc["text"], metadata={"source": doc["source"]})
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
