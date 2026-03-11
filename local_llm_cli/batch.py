from __future__ import annotations

import logging

from .backends.base import LLMBackend, QueryResult

logger = logging.getLogger(__name__)


def process_batch(
    backend: LLMBackend,
    queries: list[tuple[str | None, str]],
    *,
    system_prompt: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 512,
) -> list[QueryResult]:
    prompts = [q for _, q in queries]
    ids = [qid for qid, _ in queries]

    responses = backend.generate_batch(
        prompts,
        system_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    model_name = getattr(backend, "model_name", None) or getattr(backend, "model", "unknown")

    results: list[QueryResult] = []
    for qid, query, response in zip(ids, prompts, responses):
        results.append(
            QueryResult(
                request_id=qid,
                query=query,
                response=response,
                model=model_name,
            )
        )
    return results
