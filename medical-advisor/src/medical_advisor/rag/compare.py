"""Compare chunking strategies: `uv run python -m medical_advisor.rag.compare`."""

from .chunking import STRATEGIES, chunk_documents, chunk_stats, load_knowledge_base
from .retriever import build_retriever

QUERIES = ["How do I treat a burn?", "difference between cold and flu", "when is a headache an emergency"]


def main() -> None:
    docs = load_knowledge_base()
    for name in STRATEGIES:
        print(f"\n=== {name} === {chunk_stats(chunk_documents(docs, name))}")
        retriever = build_retriever(name, k=1)
        for q in QUERIES:
            hit = retriever.invoke(q)[0]
            print(
                f"  Q: {q}\n     -> [{hit.metadata['source']}, score={hit.metadata['score']}] {hit.page_content[:90]!r}"
            )


if __name__ == "__main__":
    main()
