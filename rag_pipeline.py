"""
rag_pipeline.py
Free local RAG pipeline using:
- LangChain
- HuggingFace sentence-transformers embeddings
- FAISS vector store
- Ollama local LLM
"""

import os
import tempfile
from typing import Any, Dict, List

from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama


class RAGPipeline:
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 4,
        model_name: str = "llama3.2:1b",
        temperature: float = 0.2,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.model_name = model_name
        self.temperature = temperature

        self.vectorstore: FAISS | None = None
        self.chain: ConversationalRetrievalChain | None = None
        self._embeddings = self._load_embeddings()

    def _load_embeddings(self) -> HuggingFaceEmbeddings:
        return HuggingFaceEmbeddings(
            model_name=self.EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

    def _load_pdf(self, uploaded_file) -> List[Any]:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
        finally:
            os.unlink(tmp_path)

        for doc in docs:
            doc.metadata["source"] = uploaded_file.name

        return docs

    def _split_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        return splitter.split_documents(documents)

    def _build_vectorstore(self, chunks: List[Any]) -> FAISS:
        return FAISS.from_documents(chunks, self.embeddings)

    def _build_chain(self) -> ConversationalRetrievalChain:
        if self.vectorstore is None:
            raise RuntimeError("Vector store not initialized.")

        llm = ChatOllama(
            model=self.model_name,
            temperature=self.temperature,
        )

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
            k=5,
        )

        return ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            memory=memory,
            return_source_documents=True,
            verbose=False,
        )

    @property
    def embeddings(self) -> HuggingFaceEmbeddings:
        return self._embeddings

    def ingest_pdfs(self, uploaded_files) -> Dict[str, int]:
        all_docs = []
        total_pages = 0

        for file in uploaded_files:
            docs = self._load_pdf(file)
            total_pages += len(docs)
            all_docs.extend(docs)

        chunks = self._split_documents(all_docs)

        self.vectorstore = self._build_vectorstore(chunks)
        self.chain = self._build_chain()

        return {
            "num_docs": len(uploaded_files),
            "total_pages": total_pages,
            "total_chunks": len(chunks),
        }

    def query(self, question: str) -> Dict[str, Any]:
        if self.chain is None:
            raise RuntimeError("Pipeline not initialized. Upload and process PDFs first.")

        return self.chain({"question": question})

    def save_index(self, path: str) -> None:
        if self.vectorstore is None:
            raise RuntimeError("No vector store to save.")
        self.vectorstore.save_local(path)

    def load_index(self, path: str) -> None:
        self.vectorstore = FAISS.load_local(
            path,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )
        self.chain = self._build_chain()