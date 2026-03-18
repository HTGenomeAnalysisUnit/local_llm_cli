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
knowledge_app = typer.Typer(help="Manage RAG knowledge bases.", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")
app.add_typer(knowledge_app, name="knowledge")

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
    knowledge: Annotated[Optional[list[str]], typer.Option("--knowledge", "-k", help="Knowledge base name(s) for RAG (repeat for parallel multi-KB)")] = None,
    knowledge_chain: Annotated[Optional[list[str]], typer.Option("--knowledge-chain", help="Knowledge bases queried sequentially (repeat, order matters)")] = None,
    knowledge_dir: Annotated[Optional[Path], typer.Option("--knowledge-dir", help="Override knowledge directory")] = None,
    top_k: Annotated[int, typer.Option("--top-k", help="Number of knowledge chunks to retrieve per query")] = 5,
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

    # RAG: augment queries with knowledge context
    if knowledge and knowledge_chain:
        console.print("[red]Cannot use --knowledge and --knowledge-chain together.[/red]")
        raise typer.Exit(1)

    if knowledge is not None:
        kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir

        if len(knowledge) == 1:
            from .knowledge import KnowledgeRetriever

            retriever = KnowledgeRetriever(knowledge[0], kb_dir, top_k=top_k)
            console.print(
                f"Using knowledge base [bold]{knowledge[0]}[/bold] (top-{top_k} chunks per query)"
            )
        else:
            from .knowledge import MultiKnowledgeRetriever

            retriever = MultiKnowledgeRetriever(knowledge, kb_dir, top_k=top_k)
            names = ", ".join(knowledge)
            console.print(
                f"Using knowledge bases [bold]{names}[/bold] in parallel (top-{top_k} chunks per query)"
            )

        queries = [
            (qid, retriever.augment_prompt(q))
            for qid, q in queries
        ]

    elif knowledge_chain is not None:
        from .knowledge import ChainedKnowledgeRetriever

        kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir
        retriever = ChainedKnowledgeRetriever(knowledge_chain, kb_dir, top_k=top_k)
        chain_str = " → ".join(knowledge_chain)
        console.print(
            f"Using knowledge chain [bold]{chain_str}[/bold] (top-{top_k} chunks per step)"
        )
        queries = [
            (qid, retriever.augment_prompt(q))
            for qid, q in queries
        ]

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
    all_formats: Annotated[bool, typer.Option("--all", help="Show all models, not just GGUF")] = False,
) -> None:
    """Search HuggingFace for GGUF models."""
    from .models import search_remote_models

    search_remote_models(query, limit=limit, gguf_only=not all_formats)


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


# ---------------------------------------------------------------------------
# knowledge subcommands
# ---------------------------------------------------------------------------
@knowledge_app.command("create")
def knowledge_create(
    name: Annotated[str, typer.Argument(help="Name for the knowledge base")],
    input: Annotated[Path, typer.Option("--input", "-i", help="Source file (.obo, .tsv, .txt, .json, .md, .pdf, .html)")],
    embed_model: Annotated[str, typer.Option("--embed-model", help="Sentence-transformers model")] = "all-MiniLM-L6-v2",
    knowledge_dir: Annotated[Optional[Path], typer.Option("--knowledge-dir", help="Override knowledge directory")] = None,
) -> None:
    """Create a knowledge base from a source file for RAG."""
    from .knowledge import create_knowledge_base

    cfg = load_config()
    kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir

    if not input.exists():
        console.print(f"[red]Source file not found: {input}[/red]")
        raise typer.Exit(1)

    create_knowledge_base(name, input, kb_dir, embed_model=embed_model)


@knowledge_app.command("list")
def knowledge_list(
    knowledge_dir: Annotated[Optional[Path], typer.Option("--knowledge-dir", help="Override knowledge directory")] = None,
) -> None:
    """List available knowledge bases."""
    from .knowledge import list_knowledge_bases

    cfg = load_config()
    kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir
    list_knowledge_bases(kb_dir)


@knowledge_app.command("info")
def knowledge_info(
    name: Annotated[str, typer.Argument(help="Knowledge base name")],
    knowledge_dir: Annotated[Optional[Path], typer.Option("--knowledge-dir", help="Override knowledge directory")] = None,
) -> None:
    """Show details about a knowledge base."""
    from .knowledge import info_knowledge_base

    cfg = load_config()
    kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir
    info_knowledge_base(name, kb_dir)


@knowledge_app.command("remove")
def knowledge_remove(
    name: Annotated[str, typer.Argument(help="Knowledge base name to remove")],
    knowledge_dir: Annotated[Optional[Path], typer.Option("--knowledge-dir", help="Override knowledge directory")] = None,
) -> None:
    """Remove a knowledge base."""
    from .knowledge import remove_knowledge_base

    cfg = load_config()
    kb_dir = knowledge_dir if knowledge_dir is not None else cfg.knowledge_dir
    remove_knowledge_base(name, kb_dir)
