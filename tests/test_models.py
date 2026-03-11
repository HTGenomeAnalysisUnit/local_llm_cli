from pathlib import Path

from local_llm_cli.models import list_local_models, get_model_path


class TestListLocalModels:
    def test_empty_dir(self, tmp_path: Path) -> None:
        models = list_local_models(tmp_path)
        assert models == []

    def test_nonexistent_dir(self, tmp_path: Path) -> None:
        models = list_local_models(tmp_path / "does_not_exist")
        assert models == []

    def test_finds_gguf_files(self, tmp_path: Path) -> None:
        (tmp_path / "model-a.gguf").write_bytes(b"x" * 100)
        (tmp_path / "model-b.gguf").write_bytes(b"y" * 200)
        (tmp_path / "not-a-model.bin").write_bytes(b"z" * 50)

        models = list_local_models(tmp_path)
        assert len(models) == 2
        names = [m.name for m in models]
        assert "model-a" in names
        assert "model-b" in names


class TestGetModelPath:
    def test_by_name(self, tmp_path: Path) -> None:
        (tmp_path / "my-model.gguf").write_bytes(b"x" * 100)
        result = get_model_path("my-model", tmp_path)
        assert result is not None
        assert result.name == "my-model.gguf"

    def test_by_full_name(self, tmp_path: Path) -> None:
        (tmp_path / "my-model.gguf").write_bytes(b"x" * 100)
        result = get_model_path("my-model.gguf", tmp_path)
        assert result is not None
        assert result.name == "my-model.gguf"

    def test_not_found(self, tmp_path: Path) -> None:
        result = get_model_path("nonexistent", tmp_path)
        assert result is None

    def test_absolute_path(self, tmp_path: Path) -> None:
        f = tmp_path / "elsewhere" / "model.gguf"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x" * 100)
        result = get_model_path(str(f), tmp_path)
        assert result is not None
        assert result == f
