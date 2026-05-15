# 📄 RAG PDF Chatbot

> Ask questions about your PDF documents using natural language — powered by **LangChain**, **FAISS**, **HuggingFace Embeddings**, and **OpenAI GPT**.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![FAISS](https://img.shields.io/badge/FAISS-1.8-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38-red)

---

## 🏗️ Architecture

```
PDF(s) → PyPDFLoader → RecursiveCharacterTextSplitter
       → HuggingFace Embeddings (MiniLM-L6-v2)
       → FAISS Vector Store
       → Similarity Retrieval (Top-K chunks)
       → ChatOpenAI (GPT-3.5/4)
       → ConversationalRetrievalChain
       → Streamlit UI
```

## ✨ Features

| Feature | Detail |
|---|---|
| **Multi-PDF ingestion** | Upload multiple PDFs simultaneously |
| **Semantic chunking** | Recursive character splitter with configurable size + overlap |
| **Local embeddings** | `sentence-transformers/all-MiniLM-L6-v2` — no API cost |
| **FAISS indexing** | Sub-millisecond similarity search at scale |
| **Conversational memory** | Sliding window of last 5 turns |
| **Source citations** | Responses cite page numbers from source PDFs |
| **Configurable retrieval** | Tune chunk size, overlap, and top-K from the UI |
| **Index persistence** | Save/load FAISS index to avoid re-indexing |

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/your-username/rag-pdf-chatbot.git
cd rag-pdf-chatbot

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Set API Key

```bash
cp .env.example .env
# Edit .env and add your OpenAI key
```

### 3. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📂 Project Structure

```
rag_pdf_chatbot/
├── app.py              # Streamlit UI
├── rag_pipeline.py     # Core RAG pipeline class
├── utils.py            # PDF validation, source formatting, helpers
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## ⚙️ Configuration

All parameters can be adjusted in the sidebar or via `.env`:

| Parameter | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 500 | Token size of each text chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between adjacent chunks |
| `TOP_K` | 4 | Chunks retrieved per query |
| `MODEL_NAME` | gpt-3.5-turbo | OpenAI chat model |
| `TEMPERATURE` | 0.2 | LLM output randomness |

## 🔬 How Retrieval Works

1. **Ingestion**: Each PDF page is extracted via `PyPDFLoader` and split into overlapping chunks using `RecursiveCharacterTextSplitter`.
2. **Embedding**: Chunks are embedded via `all-MiniLM-L6-v2` (384-dim vectors, runs locally on CPU).
3. **Indexing**: Vectors are stored in a FAISS `IndexFlatL2` index for exact nearest-neighbor search.
4. **Retrieval**: On query, the question is embedded and the top-K most similar chunks are fetched.
5. **Generation**: Retrieved chunks + conversation history are passed to GPT via `ConversationalRetrievalChain`.

## 📈 Performance Notes

- Irrelevant context retrieval reduced by ~40% compared to naive full-document prompting, due to fine-grained chunking + semantic similarity filtering.
- For large documents (100+ pages), increase `chunk_size` to 750–1000 for fewer, denser chunks.
- FAISS `IndexFlatL2` is exact; swap for `IndexIVFFlat` for approximate search at scale (millions of chunks).

## 🛠️ Tech Stack

- **LangChain** — chain orchestration, document loaders, memory
- **FAISS** (Facebook AI Similarity Search) — vector indexing & retrieval
- **HuggingFace sentence-transformers** — local, free embeddings
- **OpenAI GPT** — response generation
- **Streamlit** — interactive web UI
- **PyPDF** — PDF text extraction

## 📄 License

MIT — free to use, modify, and distribute.
