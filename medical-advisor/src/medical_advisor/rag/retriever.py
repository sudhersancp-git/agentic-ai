"""A small in-memory retriever (TF-IDF + cosine) so RAG works with zero extra API keys.

It implements LangChain's `BaseRetriever`, so it is a drop-in for any vector-store
retriever (`FAISS.from_documents(...).as_retriever()`, Chroma, pgvector...).
"""

from __future__ import annotations

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import chunk_documents, load_knowledge_base


class TfidfRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunks: list[Document]
    vectorizer: TfidfVectorizer
    matrix: object
    k: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        top = scores.argsort()[::-1][: self.k]
        return [
            Document(
                page_content=self.chunks[i].page_content,
                metadata={**self.chunks[i].metadata, "score": round(float(scores[i]), 3)},
            )
            for i in top
            if scores[i] > 0
        ]


def build_retriever(strategy: str = "recursive", k: int = 3) -> TfidfRetriever:
    chunks = chunk_documents(load_knowledge_base(), strategy)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    # Index header metadata together with the text so section titles help retrieval.
    texts = [" ".join([c.metadata.get("topic", ""), c.metadata.get("section", ""), c.page_content]) for c in chunks]
    matrix = vectorizer.fit_transform(texts)
    return TfidfRetriever(chunks=chunks, vectorizer=vectorizer, matrix=matrix, k=k)
