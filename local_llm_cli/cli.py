from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from .config import Config, load_config, save_config

app = typer.Typer(
    name="llm-cli",
    help="Batch-process queries against local GGUF models or OpenAI-compatible endpoints.",
    no_args_is_help=True,
)
models_app = typer.Typer(help="Manage local and remote LLM models.", no_args_is_help=True)
config_app = typer.Typer(help="View and update configuration.", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")

console = Console()


class BackendChoice(str, Enum):
    local = "local"
    local_server = "local-server"
    openai = "openai"


class OutputFormat(str, Enum):
    json = "json"
    tsv = "tsv"


# ---------------------------------------------------------------------------
# query command
# ---------------------------------------------------------------------------
@app.command()
def query(
    input: Annotated[Path, typer.Option("--input", "-i", help="Input file (.json, .tsv, .txt)")],
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Output file (default: stdout)")
    ] = None,
    fmt: Annotated[OutputFormat, typer.Option("--format", "-f", help="Output format")] = OutputFormat.json,
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Model name or path")] = None,
    backend: Annotated[
        Optional[BackendChoice], typer.Option("--backend", "-b", help="Backend to use")
    ] = None,
    system_prompt: Annotated[
        Optional[str], typer.Option("--system-prompt", "-s", help="System prompt")
    ] = None,
    temperature: Annotated[float, typer.Option("--temperature", "-t", help="Sampling temperature")] = 0.7,
    max_tokens: Annotated[int, typer.Option("--max-tokens", help="Max tokens to generate")] = 512,
    n_gpu_layers: Annotated[int, typer.Option("--n-gpu-layers", help="GPU layers (-1 = all)")] = -1,
    flash_attn: Annotated[bool, typer.Option("--flash-attn/--no-flash-attn", help="Flash Attention")] = True,
    n_batch: Annotated[int, typer.Option("--n-batch", help="Batch size for prompt eval")] = 512,
    n_ctx: Annotated[int, typer.Option("--n-ctx", help="Context window size")] = 4096,
    concurrency: Annotated[int, typer.Option("--concurrency", help="Parallel requests (cloud/server)")] = 5,
    model_dir: Annotated[Optional[Path], typer.Option("--model-dir", help="Override model directory")] = None,
) -> None:
    """Run batch queries against an LLM model."""
    from .batch import process_batch
    from .io import load_queries, write_results

    cfg = load_config()
    if model_dir is not None:
        cfg.model_dir = model_dir

    # Resolve defaults from config
    backend_choice = backend or BackendChoice(cfg.default_backend)
    model_name = model or cfg.default_model
    sys_prompt = system_prompt or cfg.default_system_prompt

    if model_name is None:
        console.print("[red]No model specified. Use --model or set default_model in config.[/red]")
        raise typer.Exit(1)

    if not input.exists():
        console.print(f"[red]Input file not found: {input}[/red]")
        raise typer.Exit(1)

    queries = load_queries(input)
    console.print(f"Loaded [bold]{len(queries)}[/bold] queries from {input}")

    # Build backend
    llm_backend = _build_backend(
        backend_choice,
        model_name,
        cfg=cfg,
        n_gpu_layers=n_gpu_layers,
        flash_attn=flash_attn,
        n_batch=n_batch,
        n_ctx=n_ctx,
        concurrency=concurrency,
    )

    try:
        results = process_batch(
            llm_backend,
            queries,
            system_prompt=sys_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    finally:
        llm_backend.close()

    write_results(results, output, fmt.value)

    if output:
        console.print(f"[green]Results written to {output}[/green]")
    else:
        console.print(f"[green]Done — {len(results)} results[/green]", stderr=True)


def _build_backend(
    choice: BackendChoice,
    model_name: str,
    *,
    cfg: Config,
    n_gpu_layers: int,
    flash_attn: bool,
    n_batch: int,
    n_ctx: int,
    concurrency: int,
):
    from .models import get_model_path

    if choice == BackendChoice.local:
        from .backends.local import LocalBackend

        path = get_model_path(model_name, cfg.model_dir)
        if path is None:
            console.print(f"[red]Model '{model_name}' not found locally.[/red]")
            raise typer.Exit(1)
        return LocalBackend(
            path,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            n_batch=n_batch,
            n_ctx=n_ctx,
        )

    elif choice == BackendChoice.local_server:
        from .backends.local_server import LocalServerBackend

        path = get_model_path(model_name, cfg.model_dir)
        if path is None:
            console.print(f"[red]Model '{model_name}' not found locally.[/red]")
            raise typer.Exit(1)
        return LocalServerBackend(
            path,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            n_batch=n_batch,
            n_ctx=n_ctx,
            concurrency=concurrency,
        )

    elif choice == BackendChoice.openai:
        from .backends.openai_backend import OpenAIBackend

        if not cfg.openai_base_url or not cfg.openai_api_key:
            console.print(
                "[red]OpenAI backend requires openai_base_url and openai_api_key in config.[/red]"
            )
            raise typer.Exit(1)
        return OpenAIBackend(
            base_url=cfg.openai_base_url,
            api_key=cfg.openai_api_key,
            model=cfg.openai_model or model_name,
            concurrency=concurrency,
        )

    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# models subcommands
# ---------------------------------------------------------------------------
@models_app.command("list")
def models_list(
    model_dir: Annotated[Optional[Path], typer.Option("--model-dir", help="Override model directory")] = None,
) -> None:
    """List locally downloaded models."""
    from .models import print_local_models

    cfg = load_config()
    print_local_models(model_dir or cfg.model_dir)


@models_app.command("search")
def models_search(
    query: Annotated[str, typer.Argument(help="Search query")],
    limit: Annotated[int, typer.Option("--limit", "-n", help="Max results")] = 10,
) -> None:
    """Search HuggingFace for GGUF models."""
    from .models import search_remote_models

    search_remote_models(query, limit=limit)


@models_app.command("download")
def models_download(
    repo_id: Annotated[str, typer.Argument(help="HuggingFace repo ID (e.g. TheBloke/Llama-2-7B-GGUF)")],
    filename: Annotated[
        Optional[str], typer.Option("--filename", "-f", help="Specific GGUF filename to download")
    ] = None,
    model_dir: Annotated[Optional[Path], typer.Option("--model-dir", help="Override model directory")] = None,
) -> None:
    """Download a GGUF model from HuggingFace."""
    from .models import download_model

    cfg = load_config()
    download_model(repo_id, filename, model_dir or cfg.model_dir)


@models_app.command("info")
def models_info(
    name: Annotated[str, typer.Argument(help="Model name or path")],
    model_dir: Annotated[Optional[Path], typer.Option("--model-dir", help="Override model directory")] = None,
) -> None:
    """Show details about a local model."""
    from .models import print_model_info

    cfg = load_config()
    print_model_info(name, model_dir or cfg.model_dir)


@models_app.command("remove")
def models_remove(
    name: Annotated[str, typer.Argument(help="Model name to remove")],
    model_dir: Annotated[Optional[Path], typer.Option("--model-dir", help="Override model directory")] = None,
) -> None:
    """Remove a locally downloaded model."""
    from .models import remove_model

    cfg = load_config()
    remove_model(name, model_dir or cfg.model_dir)


# ---------------------------------------------------------------------------
# config subcommands
# ---------------------------------------------------------------------------
@config_app.command("show")
def config_show() -> None:
    """Show current configuration."""
    from rich.table import Table

    cfg = load_config()
    table = Table(title="Configuration")
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for key, value in cfg.model_dump().items():
        display = str(value) if value is not None else "[dim]not set[/dim]"
        table.add_row(key, display)
    console.print(table)


@config_app.command("set")
def config_set(
    key: Annotated[str, typer.Argument(help="Config key to set")],
    value: Annotated[str, typer.Argument(help="Value to set")],
) -> None:
    """Set a configuration value."""
    cfg = load_config()
    data = cfg.model_dump()

    if key not in data:
        console.print(f"[red]Unknown config key: {key}[/red]")
        console.print(f"Valid keys: {', '.join(data.keys())}")
        raise typer.Exit(1)

    # Type coercion
    current = data[key]
    if isinstance(current, bool) or key in ("flash_attn",):
        data[key] = value.lower() in ("true", "1", "yes")
    elif isinstance(current, int):
        data[key] = int(value)
    elif isinstance(current, float):
        data[key] = float(value)
    else:
        data[key] = value

    new_cfg = Config(**data)
    save_config(new_cfg)
    console.print(f"[green]{key} = {data[key]}[/green]")
