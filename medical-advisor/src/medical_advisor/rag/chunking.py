"""Chunking strategies for the RAG pipeline.

Chunking is the single biggest lever on retrieval quality. This module implements four
strategies with different trade-offs so they can be compared (see `python -m
medical_advisor.rag.compare`):

| strategy   | idea                                              | pros                          | cons                          |
|------------|---------------------------------------------------|-------------------------------|-------------------------------|
| fixed      | N characters, overlap, split anywhere             | trivial, predictable size     | cuts sentences/ideas in half  |
| recursive  | split on paragraph > line > sentence > word       | respects natural boundaries   | topic-agnostic                |
| markdown   | split on headers, keep header path as metadata    | chunks == topics, rich meta   | needs structured source       |
| semantic   | break where adjacent-sentence similarity drops    | topic-coherent, any text      | costlier, threshold tuning    |
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from sklearn.feature_extraction.text import TfidfVectorizer

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"


def load_knowledge_base(directory: Path = KNOWLEDGE_DIR) -> list[Document]:
    return [Document(page_content=p.read_text(), metadata={"source": p.name}) for p in sorted(directory.glob("*.md"))]


def fixed_chunks(docs: list[Document], chunk_size: int = 400, overlap: int = 50) -> list[Document]:
    splitter = CharacterTextSplitter(separator="", chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_documents(docs)


def recursive_chunks(docs: list[Document], chunk_size: int = 400, overlap: int = 50) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_documents(docs)


def markdown_chunks(docs: list[Document]) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "topic"), ("##", "section")], strip_headers=False)
    out: list[Document] = []
    for doc in docs:
        for chunk in splitter.split_text(doc.page_content):
            # Prefix the header path so the chunk is self-describing at retrieval time.
            chunk.metadata = {**doc.metadata, **chunk.metadata}
            out.append(chunk)
    return out


def semantic_chunks(
    docs: list[Document], threshold: float = 0.05, max_sentences: int = 5, min_chars: int = 120
) -> list[Document]:
    """Embedding-free semantic chunker.

    Sentences are vectorised with TF-IDF; a new chunk starts when the cosine similarity of
    adjacent sentences drops below `threshold` (and the chunk is at least `min_chars` long). In production swap TF-IDF for real
    embeddings (e.g. LangChain's `SemanticChunker`) – the algorithm is identical.
    """
    out: list[Document] = []
    for doc in docs:
        text = re.sub(r"^#+\s*", "", doc.page_content, flags=re.MULTILINE)
        # Split on sentence punctuation only, so headings stay attached to their first sentence.
        sentences = [" ".join(s.split()) for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) < 2:
            out.append(doc)
            continue
        vectors = TfidfVectorizer(stop_words="english").fit_transform(sentences)
        current = [sentences[0]]
        for i in range(1, len(sentences)):
            sim = float((vectors[i - 1].multiply(vectors[i])).sum())  # rows are L2-normalised
            size = sum(len(x) for x in current)
            if (sim < threshold and size >= min_chars) or len(current) >= max_sentences:
                out.append(Document(page_content=" ".join(current), metadata=dict(doc.metadata)))
                current = []
            current.append(sentences[i])
        out.append(Document(page_content=" ".join(current), metadata=dict(doc.metadata)))
    return out


STRATEGIES: dict[str, Callable[[list[Document]], list[Document]]] = {
    "fixed": fixed_chunks,
    "recursive": recursive_chunks,
    "markdown": markdown_chunks,
    "semantic": semantic_chunks,
}


def chunk_documents(docs: list[Document], strategy: str = "recursive") -> list[Document]:
    try:
        return STRATEGIES[strategy](docs)
    except KeyError:
        raise ValueError(f"Unknown chunking strategy {strategy!r}; choose from {sorted(STRATEGIES)}") from None


def chunk_stats(chunks: list[Document]) -> dict[str, float]:
    sizes = np.array([len(c.page_content) for c in chunks])
    return {"chunks": len(chunks), "avg_chars": float(sizes.mean()), "min": int(sizes.min()), "max": int(sizes.max())}
