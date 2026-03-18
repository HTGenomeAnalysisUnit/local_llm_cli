"""Tests for knowledge module — parsing and retrieval logic."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_llm_cli.knowledge import parse_file


# ---------------------------------------------------------------------------
# OBO parsing
# ---------------------------------------------------------------------------

OBO_SAMPLE = """\
format-version: 1.2
ontology: efo

[Term]
id: EFO:0000001
name: experimental factor
def: "An experimental factor is a variable." [EFO:curator]
synonym: "ExFac" EXACT []

[Term]
id: EFO:0000270
name: asthma
def: "A respiratory system disease." [MONDO:patterns]
synonym: "bronchial asthma" EXACT []

[Typedef]
id: part_of
name: part of
"""


def test_parse_obo(tmp_path: Path) -> None:
    obo_file = tmp_path / "test.obo"
    obo_file.write_text(OBO_SAMPLE)

    chunks = parse_file(obo_file)
    assert len(chunks) == 2

    # First term
    assert chunks[0]["chunk_id"] == "EFO:0000001"
    assert "experimental factor" in chunks[0]["text"]
    assert "ExFac" in chunks[0]["text"]

    # Second term
    assert chunks[1]["chunk_id"] == "EFO:0000270"
    assert "asthma" in chunks[1]["text"]
    assert "bronchial asthma" in chunks[1]["text"]


# ---------------------------------------------------------------------------
# TSV parsing
# ---------------------------------------------------------------------------

TSV_SAMPLE = """\
id\tname\tdefinition
EFO:0000270\tasthma\tA respiratory system disease
EFO:0000400\tdiabetes\tA metabolic disease
"""


def test_parse_tsv(tmp_path: Path) -> None:
    tsv_file = tmp_path / "test.tsv"
    tsv_file.write_text(TSV_SAMPLE)

    chunks = parse_file(tsv_file)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "EFO:0000270"
    assert "asthma" in chunks[0]["text"]
    assert chunks[1]["chunk_id"] == "EFO:0000400"
    assert "diabetes" in chunks[1]["text"]


# ---------------------------------------------------------------------------
# TXT parsing
# ---------------------------------------------------------------------------

def test_parse_txt(tmp_path: Path) -> None:
    txt_file = tmp_path / "test.txt"
    txt_file.write_text("word " * 600)  # 600 words → 2 chunks with default 500/50

    chunks = parse_file(txt_file)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "chunk_0"
    assert chunks[1]["chunk_id"] == "chunk_1"


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def test_parse_json_dict(tmp_path: Path) -> None:
    json_file = tmp_path / "test.json"
    data = {"EFO:0000270": "asthma", "EFO:0000400": "diabetes"}
    json_file.write_text(json.dumps(data))

    chunks = parse_file(json_file)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "EFO:0000270"
    assert "asthma" in chunks[0]["text"]


def test_parse_json_list(tmp_path: Path) -> None:
    json_file = tmp_path / "test.json"
    data = ["asthma is a respiratory disease", "diabetes is metabolic"]
    json_file.write_text(json.dumps(data))

    chunks = parse_file(json_file)
    assert len(chunks) == 2
    assert chunks[0]["chunk_id"] == "chunk_0"


# ---------------------------------------------------------------------------
# Markdown parsing (uses same path as .txt)
# ---------------------------------------------------------------------------

def test_parse_markdown(tmp_path: Path) -> None:
    md_file = tmp_path / "test.md"
    md_file.write_text("# Title\n\n" + "word " * 600)

    chunks = parse_file(md_file)
    assert len(chunks) >= 2
    assert chunks[0]["chunk_id"] == "chunk_0"
    assert "Title" in chunks[0]["text"]


# ---------------------------------------------------------------------------
# HTML parsing
# ---------------------------------------------------------------------------

def test_parse_html(tmp_path: Path) -> None:
    html_file = tmp_path / "test.html"
    html_file.write_text(
        "<html><body>"
        "<h1>Title</h1>"
        "<p>" + "word " * 600 + "</p>"
        "</body></html>"
    )

    chunks = parse_file(html_file)
    assert len(chunks) >= 2
    assert chunks[0]["chunk_id"] == "chunk_0"
    assert "Title" in chunks[0]["text"] or "word" in chunks[0]["text"]


def test_parse_htm_extension(tmp_path: Path) -> None:
    htm_file = tmp_path / "test.htm"
    htm_file.write_text("<html><body><p>hello world</p></body></html>")

    chunks = parse_file(htm_file)
    assert len(chunks) >= 1
    assert "hello world" in chunks[0]["text"]


# ---------------------------------------------------------------------------
# PDF parsing
# ---------------------------------------------------------------------------

def test_parse_pdf(tmp_path: Path) -> None:
    pymupdf = pytest.importorskip("pymupdf")
    pdf_path = tmp_path / "test.pdf"

    # Create a minimal PDF with pymupdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "word " * 600)
    doc.save(str(pdf_path))
    doc.close()

    chunks = parse_file(pdf_path)
    assert len(chunks) >= 1
    assert "word" in chunks[0]["text"]
    assert chunks[0]["chunk_id"].startswith("page_0_chunk_")


# ---------------------------------------------------------------------------
# _chunk_text helper
# ---------------------------------------------------------------------------

def test_chunk_text_basic() -> None:
    from local_llm_cli.knowledge import _chunk_text

    text = "word " * 100  # 100 words
    chunks = _chunk_text(text, chunk_size=50, overlap=10)

    # 100 words, 50-word chunks, 10 overlap → stride 40 → 3 chunks
    assert len(chunks) == 3
    assert chunks[0]["chunk_id"] == "chunk_0"
    assert chunks[1]["chunk_id"] == "chunk_1"
    assert chunks[2]["chunk_id"] == "chunk_2"


def test_chunk_text_custom_prefix() -> None:
    from local_llm_cli.knowledge import _chunk_text

    chunks = _chunk_text("hello world", chunk_size=500, overlap=50, id_prefix="page_1_chunk")
    assert len(chunks) == 1
    assert chunks[0]["chunk_id"] == "page_1_chunk_0"
    assert chunks[0]["text"] == "hello world"


# ---------------------------------------------------------------------------
# Multi & Chained retrieval (mock-based)
# ---------------------------------------------------------------------------

import numpy as np


def _create_mock_kb(kb_dir: Path, name: str, chunks: list[dict], embeddings: np.ndarray) -> None:
    """Create a minimal knowledge base directory with pre-computed embeddings."""
    d = kb_dir / name
    d.mkdir(parents=True)
    meta = {
        "name": name,
        "source_file": "mock.txt",
        "n_chunks": len(chunks),
        "embed_model": "all-MiniLM-L6-v2",
        "embed_dim": embeddings.shape[1],
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    (d / "metadata.json").write_text(json.dumps(meta))
    (d / "chunks.json").write_text(json.dumps(chunks))
    np.save(d / "embeddings.npy", embeddings)


@pytest.fixture()
def mock_kbs(tmp_path, monkeypatch):
    """Create two mock KBs with known embeddings for deterministic retrieval tests.

    KB1 (traits): 3 chunks, embeddings are unit vectors along dim 0, 1, 2
    KB2 (ontology): 3 chunks, embeddings are unit vectors along dim 1, 2, 3
    """
    dim = 4
    kb_dir = tmp_path / "knowledge"

    # KB1: trait table
    kb1_chunks = [
        {"chunk_id": "T001", "text": "T001: high blood pressure"},
        {"chunk_id": "T002", "text": "T002: diabetes mellitus"},
        {"chunk_id": "T003", "text": "T003: body mass index"},
    ]
    kb1_emb = np.zeros((3, dim), dtype=np.float32)
    kb1_emb[0, 0] = 1.0  # T001 → dim 0
    kb1_emb[1, 1] = 1.0  # T002 → dim 1
    kb1_emb[2, 2] = 1.0  # T003 → dim 2

    # KB2: ontology
    kb2_chunks = [
        {"chunk_id": "EFO:0001", "text": "hypertension: elevated blood pressure"},
        {"chunk_id": "EFO:0002", "text": "diabetes: metabolic disorder"},
        {"chunk_id": "EFO:0003", "text": "obesity: excess body weight"},
    ]
    kb2_emb = np.zeros((3, dim), dtype=np.float32)
    kb2_emb[0, 1] = 1.0  # hypertension → dim 1
    kb2_emb[1, 2] = 1.0  # diabetes → dim 2
    kb2_emb[2, 3] = 1.0  # obesity → dim 3

    _create_mock_kb(kb_dir, "traits", kb1_chunks, kb1_emb)
    _create_mock_kb(kb_dir, "ontology", kb2_chunks, kb2_emb)

    # Mock the embedder: encode returns a fixed vector based on input text
    class MockModel:
        def encode(self, texts, convert_to_numpy=True):
            results = []
            for t in texts:
                vec = np.zeros(dim, dtype=np.float32)
                # Queries containing "T001" or "blood pressure" → dim 0
                if "T001" in t or "blood pressure" in t:
                    vec[0] = 1.0
                # Queries containing "T002" or "diabetes" → dim 1
                elif "T002" in t or "diabetes" in t:
                    vec[1] = 1.0
                # "T003" or "body mass" → dim 2
                elif "T003" in t or "body mass" in t:
                    vec[2] = 1.0
                else:
                    vec[0] = 0.25
                    vec[1] = 0.25
                    vec[2] = 0.25
                    vec[3] = 0.25
                return np.array(results + [vec], dtype=np.float32)
            return np.array(results, dtype=np.float32)

    monkeypatch.setattr(
        "local_llm_cli.knowledge._get_embedder",
        lambda model_name=None: MockModel(),
    )

    return kb_dir


def test_single_kb_retriever(mock_kbs):
    from local_llm_cli.knowledge import KnowledgeRetriever

    retriever = KnowledgeRetriever("traits", mock_kbs, top_k=1)
    results = retriever.retrieve("T001")
    assert len(results) == 1
    assert results[0]["chunk_id"] == "T001"


def test_single_kb_retrieve_with_scores(mock_kbs):
    from local_llm_cli.knowledge import KnowledgeRetriever

    retriever = KnowledgeRetriever("traits", mock_kbs, top_k=2)
    results = retriever.retrieve_with_scores("T001")
    assert len(results) == 2
    # First result should be T001 with score ~1.0
    score, chunk = results[0]
    assert chunk["chunk_id"] == "T001"
    assert score > 0.9


def test_multi_knowledge_retriever(mock_kbs):
    from local_llm_cli.knowledge import MultiKnowledgeRetriever

    retriever = MultiKnowledgeRetriever(["traits", "ontology"], mock_kbs, top_k=2)
    results = retriever.retrieve("T002")  # dim 1 → should match T002 and EFO:0001
    ids = [c["chunk_id"] for c in results]
    assert "T002" in ids
    assert "EFO:0001" in ids  # hypertension is also on dim 1


def test_chained_knowledge_retriever(mock_kbs):
    """Chained: query 'T001' → retrieves T001 (blood pressure) from traits
    → text 'T001: high blood pressure' encodes to dim 0 → BUT the chunk text
    triggers the 'blood pressure' match → dim 0. In ontology, dim 0 has no
    exact match, so we verify the chain actually ran by checking both KBs
    appear in the augmented prompt."""
    from local_llm_cli.knowledge import ChainedKnowledgeRetriever

    retriever = ChainedKnowledgeRetriever(
        ["traits", "ontology"], mock_kbs, top_k=1,
    )
    prompt = retriever.augment_prompt("T001")
    assert "Reference data from traits" in prompt
    assert "Reference data from ontology" in prompt
    assert "T001" in prompt  # original query is present
    # Traits KB chunk should be present
    assert "high blood pressure" in prompt


def test_chained_retriever_chain_order(mock_kbs):
    """Verify the chain passes KB1 text as query to KB2."""
    from local_llm_cli.knowledge import ChainedKnowledgeRetriever

    retriever = ChainedKnowledgeRetriever(
        ["traits", "ontology"], mock_kbs, top_k=1,
    )
    chain = retriever.retrieve_chain("T002")
    assert len(chain) == 2
    # First hop: traits KB, should find T002
    assert chain[0][0] == "traits"
    assert chain[0][1][0]["chunk_id"] == "T002"
    # Second hop: ontology KB, queried with T002's text containing "diabetes"
    # "diabetes" encodes to dim 1, which matches EFO:0001 (hypertension, also dim 1)
    assert chain[1][0] == "ontology"
    assert len(chain[1][1]) == 1
