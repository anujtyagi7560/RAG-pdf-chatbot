# 📄 RAG PDF Chatbot

> Ask questions about your PDF documents using natural language — powered by **LangChain**, **FAISS**, **HuggingFace Embeddings**, and **Ollama Local LLMs**.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![FAISS](https://img.shields.io/badge/FAISS-1.13-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red)
![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)

---

# 🏗️ Architecture

```text
PDF(s)
   ↓
PyPDFLoader
   ↓
RecursiveCharacterTextSplitter
   ↓
HuggingFace Embeddings (MiniLM-L6-v2)
   ↓
FAISS Vector Store
   ↓
Similarity Retrieval (Top-K chunks)
   ↓
Ollama Local LLM (Llama3 / Mistral / Phi3)
   ↓
ConversationalRetrievalChain
   ↓
Streamlit UI
```

# ✨ Features

| Feature | Detail |
|---|---|
| **Multi-PDF ingestion** | Upload multiple PDFs simultaneously |
| **Semantic chunking** | Recursive splitter with configurable chunk size + overlap |
| **Local embeddings** | `sentence-transformers/all-MiniLM-L6-v2` — fully free |
| **FAISS indexing** | Fast semantic similarity search |
| **Local LLM support** | Works offline using Ollama |
| **Conversational memory** | Sliding window memory for context retention |
| **Source citations** | Answers reference retrieved PDF chunks |
| **Configurable retrieval** | Tune chunk size, overlap, and top-K from UI |
| **Index persistence** | Save/load FAISS indexes |

---

# 🚀 Quick Start

## 1. Clone Repository

```bash
git clone https://github.com/anujtyagi7560/RAG-pdf-chatbot.git
cd RAG-pdf-chatbot
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux / macOS

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Install Ollama

Download Ollama:

https://ollama.com/download

Verify installation:

```bash
ollama --version
```

---

## 5. Download a Local Model

```bash
ollama run llama3.2:1b
```

Other supported models:
- `mistral`
- `phi3`
- `llama3.2`

---

## 6. Run the App

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

# 📂 Project Structure

```text
rag_pdf_chatbot/
├── app.py                # Streamlit frontend
├── rag_pipeline.py       # Core RAG pipeline
├── utils.py              # Helper utilities
├── requirements.txt
├── .gitignore
└── README.md
```

---

# ⚙️ Configuration

Configurable directly from the sidebar:

| Parameter | Description |
|---|---|
| `Chunk Size` | Size of each document chunk |
| `Chunk Overlap` | Overlap between chunks |
| `Top-K Retrieval` | Number of retrieved chunks |
| `Model Selection` | Ollama model to use |

---

# 🔬 How Retrieval Works

## 1. PDF Ingestion

PDFs are loaded using `PyPDFLoader`.

---

## 2. Chunking

Documents are split using `RecursiveCharacterTextSplitter` into overlapping semantic chunks.

---

## 3. Embedding

Each chunk is converted into vector embeddings using:

```text
sentence-transformers/all-MiniLM-L6-v2
```

Embeddings run locally on CPU.

---

## 4. Vector Indexing

Embeddings are stored inside a FAISS vector database for fast similarity retrieval.

---

## 5. Retrieval

User queries are embedded and matched against the most relevant chunks using cosine similarity.

---

## 6. Generation

Retrieved chunks + conversation history are passed to a local Ollama LLM through LangChain's `ConversationalRetrievalChain`.

---

# 📈 Performance Notes

- Fully local pipeline — no API costs.
- Works offline after models are downloaded.
- Lightweight models like `llama3.2:1b` run well on CPU laptops.
- Larger models (`mistral`, `llama3`) provide better reasoning quality.

---

# 🛠️ Tech Stack

- **LangChain** — orchestration & retrieval chains
- **FAISS** — vector similarity search
- **HuggingFace Sentence Transformers** — local embeddings
- **Ollama** — local LLM inference
- **Streamlit** — frontend UI
- **PyPDF** — PDF parsing

---

# 📄 License

MIT License — free to use, modify, and distribute.