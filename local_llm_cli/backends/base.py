from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class QueryResult:
    request_id: Optional[str]
    query: str
    response: str
    model: str
    usage: Optional[dict[str, Any]] = field(default=None)


class LLMBackend(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str: ...

    @abstractmethod
    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]: ...

    def close(self) -> None:
        pass
