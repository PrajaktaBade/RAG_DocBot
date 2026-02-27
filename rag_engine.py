# ── IMPORTS ──────────────────────────────────────────────────────────────────

from dotenv import load_dotenv
import os
import tempfile

# PDF reading
from pypdf import PdfReader

# URL/web page reading
import requests
from bs4 import BeautifulSoup

# LangChain — chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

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


# ── FUNCTION 2: Extract text from a URL ──────────────────────────────────────
def extract_text_from_url(url: str) -> str:
    """
    Fetches a web page and extracts clean readable text from it.
    Works well with documentation pages, blogs, and articles.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; DocBot/1.0)"
    }
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    # Use BeautifulSoup to parse HTML and extract clean text
    soup = BeautifulSoup(response.text, "html.parser")

    # Remove navigation, scripts, styles — we only want the main content
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Get clean text
    text = soup.get_text(separator="\n", strip=True)

    # Remove excessive blank lines
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


# ── FUNCTION 3: Build vector database from a list of documents ───────────────
def build_vectorstore(documents: list[dict], collection_name: str = "docbot") -> object:
    """
    Takes a list of documents (each with 'text' and 'source' keys),
    chunks them, embeds them, and stores in ChromaDB.

    documents format:
        [{"text": "full text...", "source": "filename.pdf"}, ...]
    """

    # Convert to LangChain Document objects with metadata
    # Metadata lets us track which source each chunk came from
    all_docs = []
    for doc in documents:
        all_docs.append(
            Document(
                page_content=doc["text"],
                metadata={"source": doc["source"]}
            )
        )

    # Split into chunks — 1000 chars with 200 overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(all_docs)

    # Create embeddings using OpenAI
    embeddings = OpenAIEmbeddings()

    # Store in ChromaDB locally
    # Each session gets a fresh collection by deleting old one first
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=".chroma",
        collection_name=collection_name
    )

    return vectorstore, len(chunks)


# ── FUNCTION 4: Answer a question using RAG ───────────────────────────────────
def answer_question(vectorstore, question: str) -> dict:
    """
    Full RAG pipeline:
    1. Convert question to embedding
    2. Find top 4 most similar chunks (cosine similarity)
    3. Send chunks + question to GPT-4o-mini
    4. Return answer + sources
    """

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Prompt template — instructs the LLM to only use the provided context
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

    # Build the chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # Get the answer
    answer = chain.invoke(question)

    # Also get the source documents for display
    source_docs = retriever.invoke(question)
    sources = list(set([doc.metadata.get("source", "Unknown") for doc in source_docs]))

    return {
        "answer": answer,
        "sources": sources
    }


# ── FUNCTION 5: Summarize all loaded documents ────────────────────────────────
def summarize_documents(documents: list[dict]) -> str:
    """
    Takes the first portion of all loaded documents and
    generates a summary of what they contain.
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Combine first 2000 words from each document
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
