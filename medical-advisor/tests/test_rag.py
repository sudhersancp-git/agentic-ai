import pytest

from medical_advisor.rag import STRATEGIES, build_retriever, chunk_documents, load_knowledge_base


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_strategy_produces_chunks(strategy):
    docs = load_knowledge_base()
    chunks = chunk_documents(docs, strategy)
    assert len(chunks) >= len(docs)
    assert all(c.page_content.strip() and "source" in c.metadata for c in chunks)


def test_markdown_chunks_carry_header_metadata():
    chunks = chunk_documents(load_knowledge_base(), "markdown")
    assert any("section" in c.metadata for c in chunks)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        chunk_documents([], "nope")


def test_retrieval_finds_relevant_doc():
    hit = build_retriever("markdown", k=1).invoke("how to treat a minor burn")[0]
    assert hit.metadata["source"] == "first-aid.md"
