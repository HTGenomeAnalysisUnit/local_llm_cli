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
