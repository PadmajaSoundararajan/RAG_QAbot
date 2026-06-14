# 🎓 Academic QA Chatbot — RAG-Based Question Answering

A **Retrieval-Augmented Generation (RAG)** chatbot that answers questions from PDF documents and YouTube video transcriptions. Ask anything about your study material and get accurate, cited answers powered by a local semantic search engine and a fast LLM.

---

## ✨ Features

- 📄 **PDF Ingestion** — Load and query any PDF document placed in the `data/` folder
- 🎥 **YouTube Transcription** — Downloads and transcribes YouTube audio using `yt-dlp` + `FasterWhisper`
- 🧠 **Semantic Search** — Retrieves the most relevant chunks using ChromaDB vector similarity
- 💬 **Conversational Memory** — Maintains isolated chat history per session via LangGraph `MemorySaver`
- 📌 **Source Citations** — Every answer includes the source document and page number
- 🌐 **Web UI** — Clean, interactive chat interface built with Streamlit

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Framework | LangChain + LangGraph |
| Vector Store | ChromaDB |
| Embeddings | `all-MiniLM-L6-v2` (local HuggingFace) |
| LLM | Groq API (`llama-3.1-8b-instant`) |
| Audio Transcription | yt-dlp + FasterWhisper |
| Document Loader | PyPDFLoader |
| UI | Streamlit |
| Package Manager | `uv` |

---

## 🔍 How It Works

```mermaid
graph TD
    subgraph Ingestion ["1. Data Ingestion (ingest.py)"]
        A[PDF Files in /data] --> C[Document Loaders]
        B[YouTube URL] -->|yt-dlp + FasterWhisper| C
        C --> D[RecursiveCharacterTextSplitter]
        D --> E[HuggingFace Embeddings all-MiniLM-L6-v2]
        E --> F[(ChromaDB Vector Store)]
    end

    subgraph Query ["2. Chat Interface (app.py)"]
        G[User Query] --> H{Similarity Search}
        F -.->|Top 3 Chunks| H
        H --> I[Prompt: Context + Query]
        I --> J[LangGraph Agent]
        K[MemorySaver - Session History] <--> J
        J --> L[Groq LLM llama-3.1-8b-instant]
        L --> M[Answer + Citations]
    end
```

1. **Ingest** — PDFs are parsed; YouTube audio is downloaded and transcribed
2. **Chunk** — Text is split into 2048-character chunks with 250-character overlap
3. **Embed** — Chunks are embedded locally using `all-MiniLM-L6-v2`
4. **Store** — Embeddings are indexed in ChromaDB
5. **Query** — User questions are semantically matched, then answered by the LLM with citations

---

## 📁 Project Structure

```
RAG/
├── app.py          # Streamlit UI + LangGraph QA logic
├── ingest.py       # Data ingestion and vector DB creation
├── config.py       # Paths, chunk sizes, YouTube URLs
├── data/           # Place your PDF files here
├── docs/           # ChromaDB vector store + YouTube audio
├── models/         # Local HuggingFace embedding model
├── pyproject.toml  # Project dependencies
└── uv.lock         # Locked dependency versions
```

---

## ⚡ Setup & Installation

This project uses [`uv`](https://github.com/astral-sh/uv) for fast, reproducible environment management.

### 1. Install `uv`

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell):**
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Clone the Repository

```bash
git clone https://github.com/akash-balakrishnan-22/RAG.git
cd RAG
```

### 3. Create Environment & Install Dependencies

```bash
uv venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows
uv sync
```

### 4. Configure Environment

Create a `.env` file in the root directory:

```env
GROQ_API_KEY="your_groq_api_key_here"
```

> Get your free Groq API key at [console.groq.com](https://console.groq.com)

---

## 🚀 Running the App

### Step 1 — Ingest Your Data

Place PDF files in the `data/` folder, then run:

```bash
uv run ingest.py
```

To also ingest a YouTube video, update the URL in `config.py` and uncomment the YouTube lines in `ingest.py`.

### Step 2 — Launch the Chat Interface

```bash
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser and start asking questions!

---

## 💡 Example Usage

```
User: What is the life cycle model in software engineering?

Bot: The life cycle model defines the phases a software project goes through...
     📌 Source: Lecture 06 - Life Cycle Model.pdf | Page: 3
```

---

## 📄 License

This project is open-source and available under the [MIT License](LICENSE).
