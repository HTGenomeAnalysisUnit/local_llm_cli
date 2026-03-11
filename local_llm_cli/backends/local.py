from __future__ import annotations

from pathlib import Path

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from .base import LLMBackend


class LocalBackend(LLMBackend):
    def __init__(
        self,
        model_path: str | Path,
        *,
        n_gpu_layers: int = -1,
        flash_attn: bool = True,
        n_batch: int = 512,
        n_ctx: int = 4096,
    ) -> None:
        from llama_cpp import Llama

        self.model_path = str(model_path)
        self._llm = Llama(
            model_path=self.model_path,
            n_gpu_layers=n_gpu_layers,
            flash_attn=flash_attn,
            n_batch=n_batch,
            n_ctx=n_ctx,
            use_mmap=True,
            use_mlock=True,
            verbose=False,
        )

    @property
    def model_name(self) -> str:
        return Path(self.model_path).stem

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        result = self._llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return result["choices"][0]["message"]["content"]

    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]:
        responses: list[str] = []
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task = progress.add_task("Processing queries...", total=len(prompts))
            for prompt in prompts:
                resp = self.generate(
                    prompt,
                    system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                responses.append(resp)
                progress.advance(task)
        return responses

    def close(self) -> None:
        del self._llm
