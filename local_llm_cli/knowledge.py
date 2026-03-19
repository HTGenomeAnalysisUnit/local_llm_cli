"""RAG knowledge store — parse files, embed chunks, retrieve context."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()

EMBED_MODEL_DEFAULT = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Parsers — turn source files into text chunks
# ---------------------------------------------------------------------------

def _parse_obo(path: Path) -> list[dict[str, str]]:
    """Parse an OBO ontology file into one chunk per [Term] stanza."""
    chunks: list[dict[str, str]] = []
    current: dict[str, str] | None = None

    with open(path) as f:
        for raw_line in f:
            line = raw_line.rstrip("\n")

            if line == "[Term]":
                if current is not None:
                    chunks.append(current)
                current = {"id": "", "name": "", "text": ""}
                continue

            if line.startswith("[") and line.endswith("]") and current is not None:
                # Other stanza types ([Typedef] etc.) — save current and stop
                chunks.append(current)
                current = None
                continue

            if current is None:
                continue

            if line.startswith("id:"):
                current["id"] = line.split(":", 1)[1].strip()
            elif line.startswith("name:"):
                current["name"] = line.split(":", 1)[1].strip()
            elif line.startswith("def:"):
                current.setdefault("def", line.split(":", 1)[1].strip())
            elif line.startswith("synonym:"):
                current.setdefault("synonyms", "")
                syn = line.split(":", 1)[1].strip()
                current["synonyms"] += f" {syn}"

            # Accumulate full text representation
            if line.strip():
                current["text"] += line + "\n"

    if current is not None:
        chunks.append(current)

    # Build final chunk text with structured representation
    result: list[dict[str, str]] = []
    for c in chunks:
        term_id = c.get("id", "")
        name = c.get("name", "")
        definition = c.get("def", "")
        synonyms = c.get("synonyms", "").strip()

        parts = []
        if term_id:
            parts.append(f"ID: {term_id}")
        if name:
            parts.append(f"Name: {name}")
        if definition:
            parts.append(f"Definition: {definition}")
        if synonyms:
            parts.append(f"Synonyms: {synonyms}")
        parts.append("")  # separator
        parts.append(c.get("text", "").strip())

        result.append({
            "chunk_id": term_id or f"chunk_{len(result)}",
            "text": "\n".join(parts),
        })

    return result


def _parse_tsv(path: Path) -> list[dict[str, str]]:
    """Parse TSV: first column = chunk_id, remaining columns joined as text."""
    import csv

    chunks: list[dict[str, str]] = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            chunk_id = row[0].strip()
            text = "\t".join(row).strip()
            if header:
                # Include header labels for context
                labeled = " | ".join(
                    f"{h}: {v}" for h, v in zip(header, row) if v.strip()
                )
                text = labeled
            chunks.append({"chunk_id": chunk_id, "text": text})
    return chunks


def _chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
    id_prefix: str = "chunk",
) -> list[dict[str, str]]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    chunks: list[dict[str, str]] = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({"chunk_id": f"{id_prefix}_{idx}", "text": chunk_text})
        start += chunk_size - overlap
        idx += 1
    return chunks


def _parse_txt(path: Path, chunk_size: int = 500, overlap: int = 50) -> list[dict[str, str]]:
    """Split plain text into overlapping word-based chunks."""
    content = path.read_text()
    return _chunk_text(content, chunk_size, overlap)


def _parse_pdf(path: Path, chunk_size: int = 500, overlap: int = 50) -> list[dict[str, str]]:
    """Extract text from PDF pages and split into overlapping chunks."""
    try:
        import pymupdf
    except ImportError:
        raise ImportError(
            "pymupdf is required for PDF knowledge ingestion.\n"
            "Install with: uv sync --group knowledge"
        )
    chunks: list[dict[str, str]] = []
    with pymupdf.open(path) as doc:
        for page_idx, page in enumerate(doc):
            page_text = page.get_text()
            if not page_text.strip():
                continue
            page_chunks = _chunk_text(
                page_text, chunk_size, overlap,
                id_prefix=f"page_{page_idx}_chunk",
            )
            chunks.extend(page_chunks)
    return chunks


def _parse_html(path: Path, chunk_size: int = 500, overlap: int = 50) -> list[dict[str, str]]:
    """Extract visible text from HTML and split into overlapping chunks."""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "beautifulsoup4 is required for HTML knowledge ingestion.\n"
            "Install with: uv sync --group knowledge"
        )
    html = path.read_text()
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n")
    return _chunk_text(text, chunk_size, overlap)


def parse_file(path: Path) -> list[dict[str, str]]:
    """Auto-detect format and return list of {chunk_id, text} dicts."""
    suffix = path.suffix.lower()
    if suffix == ".obo":
        return _parse_obo(path)
    elif suffix == ".tsv":
        return _parse_tsv(path)
    elif suffix in (".txt", ".csv", ".md"):
        return _parse_txt(path)
    elif suffix == ".pdf":
        return _parse_pdf(path)
    elif suffix in (".html", ".htm"):
        return _parse_html(path)
    elif suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            return [
                {"chunk_id": str(k), "text": f"{k}: {v}" if isinstance(v, str) else f"{k}: {json.dumps(v)}"}
                for k, v in data.items()
            ]
        elif isinstance(data, list):
            return [
                {"chunk_id": f"chunk_{i}", "text": str(item)}
                for i, item in enumerate(data)
            ]
        raise ValueError("JSON must be a dict or list")
    else:
        # Try as plain text
        return _parse_txt(path)


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _get_embedder(model_name: str = EMBED_MODEL_DEFAULT):
    """Load sentence-transformers model (lazy import)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers is required for knowledge features.\n"
            "Install with: uv sync --group knowledge"
        )
    return SentenceTransformer(model_name)


def _embed_texts(texts: list[str], model_name: str = EMBED_MODEL_DEFAULT) -> np.ndarray:
    """Embed a list of texts and return (n, dim) float32 array."""
    model = _get_embedder(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings.astype(np.float32)


# ---------------------------------------------------------------------------
# Knowledge store operations
# ---------------------------------------------------------------------------

def create_knowledge_base(
    name: str,
    source_path: Path,
    knowledge_dir: Path,
    *,
    embed_model: str = EMBED_MODEL_DEFAULT,
) -> None:
    """Parse source file, generate embeddings, save knowledge base."""
    kb_dir = knowledge_dir / name
    if kb_dir.exists():
        console.print(f"[red]Knowledge base '{name}' already exists. Remove it first.[/red]")
        return

    console.print(f"Parsing [bold]{source_path.name}[/bold]...")
    chunks = parse_file(source_path)
    if not chunks:
        console.print("[red]No content extracted from the file.[/red]")
        return

    console.print(f"Extracted [bold]{len(chunks)}[/bold] chunks")

    texts = [c["text"] for c in chunks]
    console.print(f"Generating embeddings with [bold]{embed_model}[/bold]...")
    embeddings = _embed_texts(texts, embed_model)

    # Save
    kb_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "name": name,
        "source_file": str(source_path),
        "n_chunks": len(chunks),
        "embed_model": embed_model,
        "embed_dim": int(embeddings.shape[1]),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (kb_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (kb_dir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False) + "\n")
    np.save(kb_dir / "embeddings.npy", embeddings)

    console.print(
        f"[green]Knowledge base '{name}' created — "
        f"{len(chunks)} chunks, dim={embeddings.shape[1]}[/green]"
    )


def list_knowledge_bases(knowledge_dir: Path) -> None:
    """Print a table of available knowledge bases."""
    if not knowledge_dir.exists():
        console.print("[dim]No knowledge bases found.[/dim]")
        return

    table = Table(title="Knowledge Bases")
    table.add_column("Name", style="cyan")
    table.add_column("Chunks", justify="right")
    table.add_column("Embed Model")
    table.add_column("Source")
    table.add_column("Created")

    found = False
    for kb_dir in sorted(knowledge_dir.iterdir()):
        meta_path = kb_dir / "metadata.json"
        if not meta_path.exists():
            continue
        found = True
        meta = json.loads(meta_path.read_text())
        table.add_row(
            meta["name"],
            str(meta["n_chunks"]),
            meta.get("embed_model", "?"),
            Path(meta.get("source_file", "?")).name,
            meta.get("created_at", "?")[:10],
        )

    if found:
        console.print(table)
    else:
        console.print("[dim]No knowledge bases found.[/dim]")


def remove_knowledge_base(name: str, knowledge_dir: Path) -> None:
    """Delete a knowledge base."""
    kb_dir = knowledge_dir / name
    if not kb_dir.exists():
        console.print(f"[red]Knowledge base '{name}' not found.[/red]")
        return
    shutil.rmtree(kb_dir)
    console.print(f"[green]Removed knowledge base '{name}'[/green]")


def info_knowledge_base(name: str, knowledge_dir: Path) -> None:
    """Show details about a knowledge base."""
    kb_dir = knowledge_dir / name
    meta_path = kb_dir / "metadata.json"
    if not meta_path.exists():
        console.print(f"[red]Knowledge base '{name}' not found.[/red]")
        return

    meta = json.loads(meta_path.read_text())
    table = Table(title=f"Knowledge Base: {name}")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for k, v in meta.items():
        table.add_row(k, str(v))

    # Show disk size
    total_bytes = sum(f.stat().st_size for f in kb_dir.rglob("*") if f.is_file())
    if total_bytes > 1_000_000:
        table.add_row("disk_size", f"{total_bytes / 1_000_000:.1f} MB")
    else:
        table.add_row("disk_size", f"{total_bytes / 1_000:.1f} KB")

    console.print(table)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

class KnowledgeRetriever:
    """Loads a knowledge base and retrieves top-k chunks for queries."""

    def __init__(self, name: str, knowledge_dir: Path, *, top_k: int = 5) -> None:
        kb_dir = knowledge_dir / name
        meta_path = kb_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Knowledge base '{name}' not found in {knowledge_dir}")

        meta = json.loads(meta_path.read_text())
        self.name = name
        self.embed_model = meta["embed_model"]
        self.top_k = top_k

        self._chunks: list[dict[str, str]] = json.loads((kb_dir / "chunks.json").read_text())
        self._embeddings: np.ndarray = np.load(kb_dir / "embeddings.npy")
        self._model = _get_embedder(self.embed_model)

        # Pre-normalize embeddings for cosine similarity
        norms = np.linalg.norm(self._embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        self._normed = self._embeddings / norms

    def retrieve_with_scores(self, query: str) -> list[tuple[float, dict[str, str]]]:
        """Return top-k chunks with cosine similarity scores."""
        q_emb = self._model.encode([query], convert_to_numpy=True).astype(np.float32)
        q_norm = q_emb / np.linalg.norm(q_emb)
        scores = (self._normed @ q_norm.T).squeeze()
        top_indices = np.argsort(scores)[::-1][: self.top_k]
        return [(float(scores[i]), self._chunks[i]) for i in top_indices]

    def retrieve(self, query: str) -> list[dict[str, str]]:
        """Return top-k most relevant chunks for a query."""
        return [chunk for _, chunk in self.retrieve_with_scores(query)]

    def build_context(self, query: str) -> str:
        """Retrieve relevant chunks and format as context block."""
        chunks = self.retrieve(query)
        return "\n---\n".join(c["text"] for c in chunks)

    def augment_prompt(self, query: str) -> str:
        """Prepend retrieved context to the query."""
        context = self.build_context(query)
        return (
            f"Use the following reference information to answer the question.\n\n"
            f"--- Reference data ---\n{context}\n--- End reference data ---\n\n"
            f"{query}"
        )


class MultiKnowledgeRetriever:
    """Queries multiple knowledge bases in parallel and merges results by score."""

    def __init__(
        self,
        names: list[str],
        knowledge_dir: Path,
        *,
        top_k: int = 5,
    ) -> None:
        self.top_k = top_k
        # Each sub-retriever gets top_k so we have enough candidates to re-rank
        self._retrievers = [
            KnowledgeRetriever(n, knowledge_dir, top_k=top_k) for n in names
        ]

    def retrieve_with_scores(self, query: str) -> list[tuple[float, dict[str, str]]]:
        """Retrieve from all KBs, merge, and return globally top-k by score."""
        all_results: list[tuple[float, dict[str, str]]] = []
        for retriever in self._retrievers:
            all_results.extend(retriever.retrieve_with_scores(query))
        all_results.sort(key=lambda x: x[0], reverse=True)
        return all_results[: self.top_k]

    def retrieve(self, query: str) -> list[dict[str, str]]:
        return [chunk for _, chunk in self.retrieve_with_scores(query)]

    def build_context(self, query: str) -> str:
        chunks = self.retrieve(query)
        return "\n---\n".join(c["text"] for c in chunks)

    def augment_prompt(self, query: str) -> str:
        context = self.build_context(query)
        return (
            f"Use the following reference information to answer the question.\n\n"
            f"--- Reference data ---\n{context}\n--- End reference data ---\n\n"
            f"{query}"
        )


class ChainedKnowledgeRetriever:
    """Queries knowledge bases sequentially — output of KB[N] feeds KB[N+1]."""

    def __init__(
        self,
        names: list[str],
        knowledge_dir: Path,
        *,
        top_k: int = 5,
    ) -> None:
        self.names = names
        self.top_k = top_k
        self._retrievers = [
            KnowledgeRetriever(n, knowledge_dir, top_k=top_k) for n in names
        ]

    def retrieve_chain(self, query: str) -> list[tuple[str, list[dict[str, str]]]]:
        """Return list of (kb_name, chunks) for the full chain."""
        results: list[tuple[str, list[dict[str, str]]]] = []
        current_query = query
        for name, retriever in zip(self.names, self._retrievers):
            chunks = retriever.retrieve(current_query)
            results.append((name, chunks))
            # Use retrieved chunk text as the query for the next KB
            current_query = " ".join(c["text"] for c in chunks)
        return results

    def build_context(self, query: str) -> str:
        chain = self.retrieve_chain(query)
        sections: list[str] = []
        for name, chunks in chain:
            chunk_text = "\n---\n".join(c["text"] for c in chunks)
            sections.append(f"--- Reference data from {name} ---\n{chunk_text}")
        sections.append("--- End reference data ---")
        return "\n\n".join(sections)

    def augment_prompt(self, query: str) -> str:
        context = self.build_context(query)
        return (
            f"Use the following reference information to answer the question.\n\n"
            f"{context}\n\n"
            f"{query}"
        )
