# 📚 DocBot — Documentation Assistant

> Upload any PDF or paste any documentation URL and ask questions about it in plain English. No more ctrl+F. No more reading through 100 pages to find one answer.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-Latest-green?style=flat)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-orange?style=flat)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-purple?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-red?style=flat)

---

## 📌 What This Does

DocBot is a RAG-powered documentation assistant. Load any PDF files or documentation URLs, then ask questions in natural language. DocBot finds the most relevant sections and generates accurate, grounded answers — with source attribution so you always know where the answer came from.

---

## ✨ Features

- 📄 **Multi-PDF Upload** — upload multiple PDFs at once, all searchable together
- 🌐 **URL Support** — paste any documentation or article URL and query it instantly
- 🔍 **Semantic Search** — finds answers by meaning, not just keywords
- 📎 **Source Attribution** — every answer shows which document it came from
- 📋 **One-click Summary** — summarize all loaded documents instantly
- 💬 **Conversation History** — scroll back through all your Q&A in the session
- ⚡ **Quick Action Buttons** — common questions pre-built for instant use

---

## 🖥️ Demo

```
1. Upload a PDF (e.g. product manual, research paper, company policy)
   OR paste a URL (e.g. https://docs.python.org/3/tutorial/)

2. Click "Load & Process"

3. Ask: "How do I install this?"
         "What are the system requirements?"
         "Explain what X means"
         "What does the getting started section say?"

4. Get a precise answer with the source document cited
```

---

## 🏗️ How It Works

```
PDF Files / URLs
      ↓
Extract Text (pypdf / BeautifulSoup)
      ↓
Split into Chunks (LangChain RecursiveCharacterTextSplitter)
chunk_size=1000, chunk_overlap=200
      ↓
Convert to Embedding Vectors (OpenAI Embeddings)
      ↓
Store in Vector Database (ChromaDB — local)
      ↓
User asks a Question
      ↓
Question → Embedding → Cosine Similarity Search
      ↓
Top 4 Most Relevant Chunks Retrieved + Source Metadata
      ↓
Chunks + Question + System Prompt → GPT-4o-mini
      ↓
Grounded Answer + Sources returned to User
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `pypdf` | Extract text from PDF files |
| `beautifulsoup4` | Extract clean text from web pages and documentation URLs |
| `requests` | Fetch web page content |
| `LangChain` | Chunking, embedding pipeline, retrieval chain |
| `langchain-text-splitters` | Split documents into overlapping chunks |
| `langchain-core` | LCEL chain for retrieval + generation |
| `ChromaDB` | Local vector database — stores all embeddings |
| `OpenAI Embeddings` | Convert text to vectors |
| `OpenAI GPT-4o-mini` | Generate final answers from retrieved context |
| `Streamlit` | Two-column web UI |
| `python-dotenv` | Secure API key loading |

---

## 📁 Project Structure

```
docbot/
├── app.py               # Streamlit web interface (two-column layout)
├── rag_engine.py        # Core RAG logic — PDF, URL, chunking, embedding, Q&A
├── requirements.txt     # All Python dependencies
├── .env                 # Your OpenAI API key (never commit this)
├── .gitignore           # Keeps .env and venv out of Git
└── README.md            # This file
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10 or higher
- OpenAI API key — [get one here](https://platform.openai.com/api-keys)
- ~$5 credit on your OpenAI account

### 1. Clone the repository
```bash
git clone https://github.com/your-username/docbot.git
cd docbot
```

### 2. Create and activate virtual environment
```bash
python -m venv venv

# Mac/Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key
Open `.env` and replace the placeholder:
```
OPENAI_API_KEY=sk-your-actual-key-goes-here
```

### 5. Run the app
```bash
streamlit run app.py
```

Browser opens automatically at `http://localhost:8501`

---

## 🚀 How to Use

### Loading Documents
- **PDFs** — click the upload area on the left, select one or multiple PDF files
- **URL** — paste any documentation URL (works best with text-heavy pages)
- Click **Load & Process** — takes 10–30 seconds depending on document size

### Asking Questions
- Type any question in the input box and click **Ask DocBot**
- Or use the **Quick Action** buttons for common queries:
  - 📋 Summarize Documents
  - 🗂️ What topics are covered?
  - 🚀 How do I get started?

### Reading Answers
- Every answer shows which source document it came from
- If DocBot can't find the answer in the documents, it will tell you honestly

---

## 💡 Best Use Cases

| Use Case | What to Upload |
|----------|---------------|
| Understand a new tool | Official documentation PDF or docs URL |
| Research a paper | Upload the PDF, ask about methodology/findings |
| Navigate company policies | Upload HR policy PDFs |
| Learn a framework | Paste the official docs URL |
| Understand a product manual | Upload the manual PDF |

---

## 🔧 Troubleshooting

| Error | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `source venv/bin/activate` then `pip install -r requirements.txt` |
| `AuthenticationError` | Check `.env` — no spaces around `=`, key starts with `sk-` |
| PDF shows no text | PDF may be scanned/image-based — try a different PDF |
| URL fetch fails | Some sites block scrapers — try copying content into a PDF instead |
| Slow processing | Large documents take longer — wait for the spinner to finish |

---

## 🔮 Future Improvements

- [ ] Support `.docx` and `.txt` file uploads
- [ ] Show exact page numbers where answers were found
- [ ] Persistent storage — save vector DB between sessions
- [ ] Multi-user support with session isolation
- [ ] Deploy on Streamlit Cloud with a public URL
- [ ] Export Q&A history as PDF report

---

## 📚 Concepts Demonstrated

- **RAG Pipeline** — full end-to-end retrieval augmented generation
- **Multi-source ingestion** — combining PDFs and web content into one vector store
- **Metadata tracking** — every chunk remembers which document it came from
- **Semantic search** — meaning-based retrieval using cosine similarity
- **Prompt engineering** — system prompt constrains answers to loaded documents only
- **LangChain LCEL** — modern chain syntax for clean, composable pipelines

---

## 📄 License

MIT License — free to use, modify, and share.

---

## 🙋 Author

**Your Name**
- LinkedIn: [your-linkedin](https://linkedin.com/in/your-profile)
- GitHub: [your-github](https://github.com/your-username)
