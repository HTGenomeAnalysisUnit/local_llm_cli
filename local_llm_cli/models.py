from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()


@dataclass
class ModelInfo:
    name: str
    path: Path
    size_bytes: int

    @property
    def size_human(self) -> str:
        size = self.size_bytes
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} PB"


def list_local_models(model_dir: Path) -> list[ModelInfo]:
    if not model_dir.exists():
        return []
    models: list[ModelInfo] = []
    for f in sorted(model_dir.iterdir()):
        if f.is_file() and f.suffix == ".gguf":
            models.append(ModelInfo(name=f.stem, path=f, size_bytes=f.stat().st_size))
    return models


def print_local_models(model_dir: Path) -> None:
    models = list_local_models(model_dir)
    if not models:
        console.print("[yellow]No local models found.[/yellow]")
        console.print(f"Model directory: {model_dir}")
        return
    table = Table(title="Local Models")
    table.add_column("Name", style="cyan")
    table.add_column("Size", justify="right", style="green")
    table.add_column("Path", style="dim")
    for m in models:
        table.add_row(m.name, m.size_human, str(m.path))
    console.print(table)


def search_remote_models(query: str, limit: int = 10, *, gguf_only: bool = True) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    kwargs: dict = dict(search=query, sort="downloads", limit=limit)
    if gguf_only:
        kwargs["filter"] = "gguf"

    models = api.list_models(**kwargs)

    title_suffix = " (GGUF only)" if gguf_only else " (all formats)"
    table = Table(title=f"HuggingFace Models matching '{query}'{title_suffix}")
    table.add_column("Repository", style="cyan")
    table.add_column("Downloads", justify="right", style="green")
    table.add_column("Tags", style="dim")

    count = 0
    for model in models:
        tags = ", ".join(model.tags[:5]) if model.tags else ""
        table.add_row(model.id, str(model.downloads or 0), tags)
        count += 1

    if count == 0:
        console.print(f"[yellow]No models found for '{query}'[/yellow]")
        if gguf_only:
            console.print("[dim]Tip: use --all to search across all model formats[/dim]")
    else:
        console.print(table)


def list_repo_gguf_files(repo_id: str) -> list[dict[str, str | int]]:
    from huggingface_hub import HfApi

    api = HfApi()
    files = api.list_repo_files(repo_id)
    gguf_files: list[dict[str, str | int]] = []
    repo_info = api.repo_info(repo_id)
    siblings = repo_info.siblings or []
    size_map = {s.rfilename: s.size for s in siblings if s.size is not None}

    for f in files:
        if f.endswith(".gguf"):
            gguf_files.append({"filename": f, "size": size_map.get(f, 0)})
    return gguf_files


def download_model(
    repo_id: str,
    filename: str | None,
    model_dir: Path,
) -> Path:
    from huggingface_hub import hf_hub_download

    model_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        gguf_files = list_repo_gguf_files(repo_id)
        if not gguf_files:
            console.print(f"[red]No .gguf files found in {repo_id}[/red]")
            console.print(
                "[yellow]This repo likely uses safetensors/transformers format.\n"
                "GGUF quantized versions are usually published by community quantizers.\n"
                "Try searching for a GGUF version:[/yellow]\n"
                f"  llm-cli models search \"{repo_id.split('/')[-1]} GGUF\""
            )
            return model_dir  # early return, nothing downloaded
        if len(gguf_files) == 1:
            filename = str(gguf_files[0]["filename"])
        else:
            console.print(f"\n[bold]Available GGUF files in {repo_id}:[/bold]")
            for i, f in enumerate(gguf_files, 1):
                size = f["size"]
                if isinstance(size, int) and size > 0:
                    size_str = ModelInfo(name="", path=Path(), size_bytes=size).size_human
                else:
                    size_str = "unknown"
                console.print(f"  {i}. {f['filename']} ({size_str})")

            choice = console.input("\nSelect file number: ")
            idx = int(choice) - 1
            if idx < 0 or idx >= len(gguf_files):
                raise ValueError("Invalid selection")
            filename = str(gguf_files[idx]["filename"])

    console.print(f"[bold]Downloading {repo_id}/{filename}...[/bold]")
    cached_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(model_dir),
    )

    dest = model_dir / Path(filename).name
    cached = Path(cached_path)
    if cached.resolve() != dest.resolve():
        shutil.move(str(cached), str(dest))

    console.print(f"[green]Saved to {dest}[/green]")
    return dest


def remove_model(name: str, model_dir: Path) -> None:
    path = get_model_path(name, model_dir)
    if path is None:
        console.print(f"[red]Model '{name}' not found[/red]")
        return
    confirm = console.input(f"Delete {path}? [y/N]: ")
    if confirm.lower() == "y":
        os.remove(path)
        console.print(f"[green]Deleted {path}[/green]")
    else:
        console.print("[yellow]Cancelled[/yellow]")


def get_model_path(name_or_path: str, model_dir: Path) -> Path | None:
    # Check as absolute / relative path first
    p = Path(name_or_path)
    if p.is_file():
        return p

    # Check in model directory by exact name
    candidate = model_dir / name_or_path
    if candidate.is_file():
        return candidate

    # Try appending .gguf
    candidate = model_dir / f"{name_or_path}.gguf"
    if candidate.is_file():
        return candidate

    return None


def print_model_info(name: str, model_dir: Path) -> None:
    path = get_model_path(name, model_dir)
    if path is None:
        console.print(f"[red]Model '{name}' not found[/red]")
        return

    info = ModelInfo(name=path.stem, path=path, size_bytes=path.stat().st_size)
    table = Table(title=f"Model: {info.name}")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Name", info.name)
    table.add_row("Path", str(info.path))
    table.add_row("Size", info.size_human)
    table.add_row("Format", path.suffix.lstrip(".").upper())
    console.print(table)
