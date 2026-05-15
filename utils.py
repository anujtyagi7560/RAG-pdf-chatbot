"""
utils.py
Helper utilities for the RAG PDF Chatbot.
"""

from typing import List, Any
import re


def validate_pdf(uploaded_file) -> bool:
    """
    Basic validation: check file magic bytes for PDF signature (%PDF).
    Returns True if valid, False otherwise.
    """
    try:
        header = uploaded_file.read(5)
        uploaded_file.seek(0)  # Reset pointer so loader can re-read
        return header.startswith(b"%PDF-")
    except Exception:
        return False


def format_sources(source_documents: List[Any]) -> List[str]:
    """
    Extract unique source labels from retrieved LangChain Documents.
    Returns a deduplicated list of strings like "report.pdf (p.3)".
    """
    seen = set()
    labels = []

    for doc in source_documents:
        meta = doc.metadata if hasattr(doc, "metadata") else {}
        source = meta.get("source", "Unknown")
        page = meta.get("page", None)

        if page is not None:
            label = f"{source} (p.{int(page) + 1})"
        else:
            label = source

        if label not in seen:
            seen.add(label)
            labels.append(label)

    return labels


def clean_text(text: str) -> str:
    """
    Light text cleanup: collapse excessive whitespace / newlines.
    Useful when PDFs have noisy extracted text.
    """
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def truncate_text(text: str, max_chars: int = 300) -> str:
    """Truncate text to max_chars with ellipsis."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + " …"
