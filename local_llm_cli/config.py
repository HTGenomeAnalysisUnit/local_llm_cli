from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

CONFIG_DIR = Path.home() / ".config" / "local-llm-cli"
CONFIG_PATH = CONFIG_DIR / "config.toml"
DEFAULT_MODEL_DIR = Path.home() / ".local" / "share" / "local-llm-cli" / "models"
DEFAULT_KNOWLEDGE_DIR = Path.home() / ".local" / "share" / "local-llm-cli" / "knowledge"


class Config(BaseModel):
    model_dir: Path = Field(default=DEFAULT_MODEL_DIR)
    knowledge_dir: Path = Field(default=DEFAULT_KNOWLEDGE_DIR)
    default_model: Optional[str] = None
    default_backend: Literal["local", "local-server", "openai"] = "local"

    # OpenAI-compatible API settings
    openai_base_url: Optional[str] = None
    openai_api_key: Optional[str] = None
    openai_model: Optional[str] = None

    # Generation defaults
    default_system_prompt: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512

    # GPU / llama.cpp defaults
    n_gpu_layers: int = -1
    flash_attn: bool = True
    n_batch: int = 512
    n_ctx: int = 4096


def load_config() -> Config:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "rb") as f:
            data = tomllib.load(f)
        return Config(**data)
    return Config()


def save_config(config: Config) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for key, value in config.model_dump().items():
        if value is None:
            continue
        if isinstance(value, bool):
            lines.append(f"{key} = {str(value).lower()}")
        elif isinstance(value, (int, float)):
            lines.append(f"{key} = {value}")
        elif isinstance(value, Path):
            lines.append(f'{key} = "{value}"')
        else:
            lines.append(f'{key} = "{value}"')
    CONFIG_PATH.write_text("\n".join(lines) + "\n")
