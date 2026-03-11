import json
import tempfile
from pathlib import Path

from local_llm_cli.backends.base import QueryResult
from local_llm_cli.io import load_queries, write_results


class TestLoadQueriesJson:
    def test_json_list(self, tmp_path: Path) -> None:
        data = ["What is Python?", "What is 2+2?", "Explain gravity"]
        f = tmp_path / "queries.json"
        f.write_text(json.dumps(data))

        result = load_queries(f)
        assert len(result) == 3
        assert result[0] == ("q_1", "What is Python?")
        assert result[1] == ("q_2", "What is 2+2?")
        assert result[2] == ("q_3", "Explain gravity")

    def test_json_dict(self, tmp_path: Path) -> None:
        data = {"bio_1": "What is DNA?", "bio_2": "What is RNA?"}
        f = tmp_path / "queries.json"
        f.write_text(json.dumps(data))

        result = load_queries(f)
        assert len(result) == 2
        assert result[0] == ("bio_1", "What is DNA?")
        assert result[1] == ("bio_2", "What is RNA?")


class TestLoadQueriesTsv:
    def test_basic_tsv(self, tmp_path: Path) -> None:
        f = tmp_path / "queries.tsv"
        f.write_text("q1\tWhat is Python?\nq2\tWhat is 2+2?\n")

        result = load_queries(f)
        assert len(result) == 2
        assert result[0] == ("q1", "What is Python?")
        assert result[1] == ("q2", "What is 2+2?")

    def test_tsv_invalid_columns(self, tmp_path: Path) -> None:
        f = tmp_path / "queries.tsv"
        f.write_text("only one column\n")

        try:
            load_queries(f)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestLoadQueriesTxt:
    def test_basic_txt(self, tmp_path: Path) -> None:
        f = tmp_path / "queries.txt"
        f.write_text("What is Python?\nWhat is 2+2?\n\nExplain gravity\n")

        result = load_queries(f)
        assert len(result) == 3
        assert result[0] == ("q_1", "What is Python?")
        assert result[1] == ("q_2", "What is 2+2?")
        assert result[2] == ("q_4", "Explain gravity")  # line 4, blank line skipped

    def test_unsupported_format(self, tmp_path: Path) -> None:
        f = tmp_path / "queries.csv"
        f.write_text("a,b\n")
        try:
            load_queries(f)
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestWriteResults:
    def _make_results(self) -> list[QueryResult]:
        return [
            QueryResult(request_id="q1", query="What is Python?", response="A programming language.", model="test"),
            QueryResult(request_id="q2", query="2+2?", response="4", model="test"),
        ]

    def test_write_json(self, tmp_path: Path) -> None:
        results = self._make_results()
        out = tmp_path / "out.json"
        write_results(results, out, "json")

        data = json.loads(out.read_text())
        assert len(data) == 2
        assert data[0]["request_id"] == "q1"
        assert data[0]["response"] == "A programming language."
        assert data[1]["request_id"] == "q2"

    def test_write_tsv(self, tmp_path: Path) -> None:
        results = self._make_results()
        out = tmp_path / "out.tsv"
        write_results(results, out, "tsv")

        lines = out.read_text().strip().split("\n")
        assert len(lines) == 3  # header + 2 rows
        assert lines[0] == "request_id\tquery\tresponse\tmodel"
        assert "q1" in lines[1]
        assert "q2" in lines[2]

    def test_write_stdout(self, capsys, tmp_path: Path) -> None:
        results = self._make_results()
        write_results(results, None, "json")
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert len(data) == 2
