from __future__ import annotations

import asyncio

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .base import LLMBackend


class OpenAIBackend(LLMBackend):
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        concurrency: int = 5,
    ) -> None:
        from openai import AsyncOpenAI

        self.model = model
        self._concurrency = concurrency
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._closed = False

    def _build_messages(
        self, prompt: str, system_prompt: str | None
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    async def _agenerate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        response = await self._client.chat.completions.create(
            model=self.model,
            messages=self._build_messages(prompt, system_prompt),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        return asyncio.get_event_loop().run_until_complete(
            self._agenerate(prompt, system_prompt, temperature=temperature, max_tokens=max_tokens)
        )

    async def _agenerate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]:
        semaphore = asyncio.Semaphore(self._concurrency)
        results: list[str | BaseException] = [None] * len(prompts)  # type: ignore[list-item]

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task = progress.add_task("Processing queries...", total=len(prompts))

            async def _run(idx: int, prompt: str) -> None:
                async with semaphore:
                    results[idx] = await self._agenerate(
                        prompt, system_prompt, temperature=temperature, max_tokens=max_tokens
                    )
                    progress.advance(task)

            await asyncio.gather(
                *(_run(i, p) for i, p in enumerate(prompts)),
                return_exceptions=True,
            )

        # Close the client while the event loop is still running
        await self._client.close()
        self._closed = True

        return [r if isinstance(r, str) else str(r) for r in results]

    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self._agenerate_batch(
                        prompts, system_prompt, temperature=temperature, max_tokens=max_tokens
                    ),
                ).result()
        return asyncio.run(
            self._agenerate_batch(
                prompts, system_prompt, temperature=temperature, max_tokens=max_tokens
            )
        )

    def close(self) -> None:
        # Client is closed inside _agenerate_batch while the event loop is
        # still running.  Nothing left to do here.
        pass
