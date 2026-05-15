import streamlit as st

from rag_pipeline import RAGPipeline
from utils import format_sources, validate_pdf

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    :root {
        --bg-primary: #0d0f14;
        --bg-secondary: #13161e;
        --bg-card: #1a1d27;
        --accent: #6c63ff;
        --accent-light: #8b85ff;
        --text-primary: #e8eaf0;
        --text-secondary: #8a8fa8;
        --border: #252836;
        --success: #4caf8a;
    }

    .stApp { background-color: var(--bg-primary); }

    [data-testid="stSidebar"] {
        background-color: var(--bg-secondary);
        border-right: 1px solid var(--border);
    }

    .user-msg {
        background: linear-gradient(135deg, #2a2740 0%, #1e1c2e 100%);
        border: 1px solid var(--accent);
        border-radius: 16px 16px 4px 16px;
        padding: 14px 18px;
        margin: 8px 0;
        color: var(--text-primary);
        font-family: 'DM Sans', sans-serif;
    }

    .bot-msg {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-left: 3px solid var(--success);
        border-radius: 4px 16px 16px 16px;
        padding: 14px 18px;
        margin: 8px 0;
        color: var(--text-primary);
        font-family: 'DM Sans', sans-serif;
    }

    .source-chip {
        display: inline-block;
        background: #1e2235;
        border: 1px solid #333750;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 11px;
        font-family: 'Space Mono', monospace;
        color: var(--text-secondary);
        margin: 3px 3px 0 0;
    }

    .header-title {
        font-family: 'Space Mono', monospace;
        font-size: 1.6rem;
        font-weight: 700;
        color: var(--text-primary);
    }

    .header-sub {
        font-family: 'DM Sans', sans-serif;
        color: var(--text-secondary);
        font-size: 0.85rem;
        margin-top: 2px;
    }

    .stat-card {
        background: var(--bg-card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 12px 16px;
        text-align: center;
        font-family: 'DM Sans', sans-serif;
    }

    .stat-val {
        font-size: 1.4rem;
        font-weight: 600;
        color: var(--accent-light);
        font-family: 'Space Mono', monospace;
    }

    .stat-label {
        font-size: 0.72rem;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
</style>
""", unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {}

with st.sidebar:
    st.markdown('<div class="header-title">📄 RAG Chat</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="header-sub">Free local PDF Q&A with Ollama + FAISS</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    st.markdown("### 🤖 Local Model")
    model_name = st.selectbox(
        "Choose Ollama model",
        ["llama3.2:1b", "llama3.2", "mistral", "phi3"],
        index=0,
        help="Make sure this model is installed in Ollama."
    )

    st.markdown("### 📂 Upload PDF")
    uploaded_files = st.file_uploader(
        "Drop your PDFs here",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    chunk_size = st.slider(
        "Chunk Size",
        200,
        1000,
        500,
        50,
        help="Size of text chunks for FAISS indexing"
    )

    chunk_overlap = st.slider(
        "Chunk Overlap",
        0,
        200,
        50,
        10,
        help="Overlap between consecutive chunks"
    )

    top_k = st.slider(
        "Top-K Retrieval",
        1,
        10,
        4,
        help="Number of chunks to retrieve per query"
    )

    process_btn = st.button(
        "🚀 Process PDFs",
        use_container_width=True,
        disabled=not uploaded_files
    )

    if process_btn and uploaded_files:
        invalid = [f.name for f in uploaded_files if not validate_pdf(f)]

        if invalid:
            st.error(f"Invalid PDF(s): {', '.join(invalid)}")
        else:
            with st.spinner("Building FAISS vector store..."):
                try:
                    pipeline = RAGPipeline(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        top_k=top_k,
                        model_name=model_name,
                    )

                    stats = pipeline.ingest_pdfs(uploaded_files)

                    st.session_state.rag_pipeline = pipeline
                    st.session_state.pdf_processed = True
                    st.session_state.doc_stats = stats
                    st.session_state.messages = []

                    st.success(
                        f"✅ Indexed {stats['total_chunks']} chunks from {stats['num_docs']} PDF(s)"
                    )

                except Exception as e:
                    st.error(f"Error: {e}")

    if st.session_state.pdf_processed and st.session_state.doc_stats:
        stats = st.session_state.doc_stats

        st.markdown("---")
        st.markdown("### 📊 Index Stats")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-val">{stats.get('num_docs', 0)}</div>
                <div class="stat-label">Documents</div>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-val">{stats.get('total_chunks', 0)}</div>
                <div class="stat-label">Chunks</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="stat-card" style="margin-top:8px">
            <div class="stat-val">{stats.get('total_pages', 0)}</div>
            <div class="stat-label">Total Pages</div>
        </div>
        """, unsafe_allow_html=True)

    if st.session_state.messages:
        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

st.markdown("## 💬 Chat with your Documents")

if not st.session_state.pdf_processed:
    st.info("👈 Upload one or more PDFs and click Process PDFs to get started.")

    st.markdown("""
    **How it works:**
    1. 📄 Upload PDF documents
    2. 🔧 FAISS indexes them using HuggingFace embeddings
    3. 💬 Ask questions in natural language
    4. 🤖 LangChain retrieves relevant chunks
    5. 🦙 Ollama generates answers locally for free
    """)

    st.warning("""
    Before running this app, install and start Ollama:

    ```bash
    ollama run llama3.2:1b
    ```
    """)

else:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(
                f'<div class="user-msg">🧑 {msg["content"]}</div>',
                unsafe_allow_html=True
            )
        else:
            sources_html = ""

            if msg.get("sources"):
                chips = "".join(
                    f'<span class="source-chip">📄 {s}</span>'
                    for s in msg["sources"]
                )
                sources_html = f'<div style="margin-top:10px">{chips}</div>'

            st.markdown(
                f'<div class="bot-msg">🤖 {msg["content"]}{sources_html}</div>',
                unsafe_allow_html=True
            )

    with st.form("chat_form", clear_on_submit=True):
        col1, col2 = st.columns([5, 1])

        with col1:
            user_query = st.text_input(
                "Ask a question",
                placeholder="e.g. What is the main conclusion of this paper?",
                label_visibility="collapsed"
            )

        with col2:
            submitted = st.form_submit_button("Send →", use_container_width=True)

    if submitted and user_query.strip():
        st.session_state.messages.append({
            "role": "user",
            "content": user_query
        })

        with st.spinner("Retrieving context and generating answer locally..."):
            try:
                result = st.session_state.rag_pipeline.query(user_query)
                answer = result["answer"]
                sources = format_sources(result.get("source_documents", []))

            except Exception as e:
                answer = f"⚠️ Error generating response: {e}"
                sources = []

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })

        st.rerun()