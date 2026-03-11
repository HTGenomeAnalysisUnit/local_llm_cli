from __future__ import annotations

import csv
import json
import sys
from io import StringIO
from pathlib import Path

from .backends.base import QueryResult


def load_queries(input_path: Path) -> list[tuple[str | None, str]]:
    suffix = input_path.suffix.lower()

    if suffix == ".json":
        return _load_json(input_path)
    elif suffix == ".tsv":
        return _load_tsv(input_path)
    elif suffix == ".txt":
        return _load_txt(input_path)
    else:
        raise ValueError(
            f"Unsupported input format '{suffix}'. Use .json, .tsv, or .txt"
        )


def _load_json(path: Path) -> list[tuple[str | None, str]]:
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, list):
        return [(f"q_{i+1}", str(item)) for i, item in enumerate(data)]
    elif isinstance(data, dict):
        return [(str(k), str(v)) for k, v in data.items()]
    else:
        raise ValueError("JSON input must be a list of strings or a {id: query} object")


def _load_tsv(path: Path) -> list[tuple[str | None, str]]:
    queries: list[tuple[str | None, str]] = []
    with open(path, newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                raise ValueError(
                    f"TSV must have exactly 2 columns (query_id, query). Got {len(row)} columns."
                )
            query_id, query = row[0].strip(), row[1].strip()
            if query:
                queries.append((query_id, query))
    return queries


def _load_txt(path: Path) -> list[tuple[str | None, str]]:
    queries: list[tuple[str | None, str]] = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                queries.append((f"q_{i}", line))
    return queries


def write_results(
    results: list[QueryResult],
    output_path: Path | None,
    fmt: str,
) -> None:
    if fmt == "json":
        content = _format_json(results)
    elif fmt == "tsv":
        content = _format_tsv(results)
    else:
        raise ValueError(f"Unsupported output format '{fmt}'. Use 'json' or 'tsv'")

    if output_path is None:
        sys.stdout.write(content)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content)


def _format_json(results: list[QueryResult]) -> str:
    records = [
        {
            "request_id": r.request_id,
            "query": r.query,
            "response": r.response,
            "model": r.model,
        }
        for r in results
    ]
    return json.dumps(records, indent=2, ensure_ascii=False) + "\n"


def _format_tsv(results: list[QueryResult]) -> str:
    buf = StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(["request_id", "query", "response", "model"])
    for r in results:
        writer.writerow([r.request_id or "", r.query, r.response, r.model])
    return buf.getvalue()
