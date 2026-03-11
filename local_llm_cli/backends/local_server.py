from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .base import LLMBackend
from .openai_backend import OpenAIBackend


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalServerBackend(LLMBackend):
    """High-throughput local backend that auto-starts a llama.cpp server with continuous batching."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_gpu_layers: int = -1,
        flash_attn: bool = True,
        n_batch: int = 512,
        n_ctx: int = 4096,
        concurrency: int = 5,
        startup_timeout: float = 120.0,
    ) -> None:
        self.model_path = str(model_path)
        self._port = _find_free_port()
        self._concurrency = concurrency

        cmd = [
            sys.executable, "-m", "llama_cpp.server",
            "--model", self.model_path,
            "--n_gpu_layers", str(n_gpu_layers),
            "--n_batch", str(n_batch),
            "--n_ctx", str(n_ctx),
            "--host", "127.0.0.1",
            "--port", str(self._port),
        ]
        if flash_attn:
            cmd.extend(["--flash_attn", "true"])

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        self._wait_for_server(startup_timeout)

        self._backend = OpenAIBackend(
            base_url=f"http://127.0.0.1:{self._port}/v1",
            api_key="local",
            model=Path(self.model_path).stem,
            concurrency=concurrency,
        )

    def _wait_for_server(self, timeout: float) -> None:
        # llama_cpp.server exposes /v1/models but no /health endpoint
        url = f"http://127.0.0.1:{self._port}/v1/models"
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                stderr = ""
                if self._process.stderr:
                    stderr = self._process.stderr.read().decode(errors="replace")
                msg = f"llama.cpp server process exited with code {self._process.returncode}"
                if stderr:
                    msg += f"\n--- server stderr ---\n{stderr.strip()}"
                raise RuntimeError(msg)
            try:
                resp = httpx.get(url, timeout=2.0)
                if resp.status_code == 200:
                    return
            except httpx.ConnectError:
                pass
            time.sleep(0.5)
        self._process.terminate()
        raise TimeoutError(
            f"llama.cpp server failed to start within {timeout}s on port {self._port}"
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
        return self._backend.generate(
            prompt, system_prompt, temperature=temperature, max_tokens=max_tokens
        )

    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]:
        return self._backend.generate_batch(
            prompts, system_prompt, temperature=temperature, max_tokens=max_tokens
        )

    def close(self) -> None:
        self._backend.close()
        self._process.terminate()
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._process.kill()
