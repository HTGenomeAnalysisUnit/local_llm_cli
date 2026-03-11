# local-llm-cli

Batch-process queries against local GGUF models or OpenAI-compatible endpoints.

## Installation

```bash
# Install with uv (recommended)
uv sync

# The CUDA-accelerated llama-cpp-python wheel is automatically selected via pyproject.toml
```

## Quick Start

```bash
# Search for models on HuggingFace
uv run llm-cli models search "llama gguf"

# Download a model
uv run llm-cli models download "bartowski/Llama-3.2-1B-Instruct-GGUF" --filename "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

# List local models
uv run llm-cli models list

# Run batch queries
uv run llm-cli query --input queries.json --output results.json --model Llama-3.2-1B-Instruct-Q4_K_M
```

## Input Formats

### Plain text (`.txt`) — one query per line
```
What is Python?
Explain quantum computing.
What is 2+2?
```

### TSV (`.tsv`) — two columns: `query_id`, `query`
```
bio_1	What is DNA?
bio_2	What is RNA?
bio_3	Explain transcription.
```

### JSON list (`.json`) — array of query strings
```json
["What is Python?", "Explain quantum computing.", "What is 2+2?"]
```

### JSON dict (`.json`) — object with `query_id: query` pairs
```json
{
  "bio_1": "What is DNA?",
  "bio_2": "What is RNA?",
  "bio_3": "Explain transcription."
}
```

## Output Formats

### JSON (`--format json`)
```json
[
  {
    "request_id": "bio_1",
    "query": "What is DNA?",
    "response": "DNA is a molecule that carries genetic information...",
    "model": "Llama-3.2-1B-Instruct-Q4_K_M"
  }
]
```

### TSV (`--format tsv`)
```
request_id	query	response	model
bio_1	What is DNA?	DNA is a molecule...	Llama-3.2-1B-Instruct-Q4_K_M
```

## Backends

| Backend | Flag | Use case | Throughput |
|---|---|---|---|
| **local** | `--backend local` | Quick tests, small batches | Sequential, good per-query |
| **local-server** | `--backend local-server` | **Large batches (100+ queries)** | Continuous batching, max GPU |
| **openai** | `--backend openai` | Cloud APIs, remote endpoints | Async parallel |

### Local backend
Loads the model directly and processes queries sequentially. Good for small batches and testing.

### Local-server backend (recommended for large batches)
Auto-starts a `llama.cpp` server with continuous batching enabled, then queries it concurrently via the OpenAI-compatible API. This maximizes GPU utilization by sharing KV-cache across parallel requests.

```bash
uv run llm-cli query \
  --input queries.json \
  --output results.json \
  --model Llama-3.2-1B-Instruct-Q4_K_M \
  --backend local-server \
  --concurrency 8
```

### OpenAI backend
Connects to any OpenAI-compatible endpoint (OpenAI, Azure, Ollama, vLLM, LM Studio, etc.).

```bash
# First configure
uv run llm-cli config set openai_base_url "https://api.openai.com/v1"
uv run llm-cli config set openai_api_key "sk-..."
uv run llm-cli config set openai_model "gpt-4o-mini"

# Then query
uv run llm-cli query --input queries.json --output results.json --backend openai --model gpt-4o-mini
```

## Configuration

Configuration is stored in `~/.config/local-llm-cli/config.toml`.

```bash
# View current config
uv run llm-cli config show

# Set defaults
uv run llm-cli config set default_model "Llama-3.2-1B-Instruct-Q4_K_M"
uv run llm-cli config set default_backend "local-server"
uv run llm-cli config set default_system_prompt "You are a helpful assistant."
uv run llm-cli config set n_ctx 8192
```

### Available config keys

| Key | Default | Description |
|---|---|---|
| `model_dir` | `~/.local/share/local-llm-cli/models` | Local model storage (also overridable with `--model-dir`) |
| `default_model` | *(not set)* | Default model name |
| `default_backend` | `local` | `local` / `local-server` / `openai` |
| `openai_base_url` | *(not set)* | OpenAI API base URL |
| `openai_api_key` | *(not set)* | OpenAI API key |
| `openai_model` | *(not set)* | Model name for OpenAI backend |
| `default_system_prompt` | *(not set)* | System prompt for all queries |
| `temperature` | `0.7` | Sampling temperature |
| `max_tokens` | `512` | Max tokens per response |
| `n_gpu_layers` | `-1` | GPU layers (-1 = all) |
| `flash_attn` | `true` | Enable Flash Attention |
| `n_batch` | `512` | Batch size for prompt eval |
| `n_ctx` | `4096` | Context window size |

## Custom Model Directory

Models are stored in `~/.local/share/local-llm-cli/models` by default. You can change this permanently or per-command:

```bash
# Set permanently in config
uv run llm-cli config set model_dir /path/to/my/models

# Override per-command with --model-dir
uv run llm-cli models list --model-dir /data/shared_models
uv run llm-cli models download "bartowski/Llama-3.2-1B-Instruct-GGUF" --model-dir /data/shared_models
uv run llm-cli query -i queries.json -m my-model --model-dir /data/shared_models
```

## GPU Optimization

The default settings are tuned for maximum GPU throughput:

- **`n_gpu_layers = -1`** — offloads all model layers to GPU
- **`flash_attn = true`** — enables Flash Attention for faster inference
- **`n_batch = 512`** — large batch size for prompt evaluation
- **`use_mmap = true`** — memory-mapped model loading
- **`use_mlock = true`** — locks model in RAM to prevent swapping

For maximum throughput on large batches, use `--backend local-server` with `--concurrency` set to match your GPU memory headroom.

## CLI Reference

```
llm-cli query            Run batch queries against an LLM model
llm-cli models list      List locally downloaded models
llm-cli models search    Search HuggingFace for GGUF models
llm-cli models download  Download a GGUF model from HuggingFace
llm-cli models info      Show details about a local model
llm-cli models remove    Remove a locally downloaded model
llm-cli config show      Show current configuration
llm-cli config set       Set a configuration value
```

## Development

```bash
# Install with dev dependencies
uv sync --group dev

# Run tests
uv run pytest tests/
```
