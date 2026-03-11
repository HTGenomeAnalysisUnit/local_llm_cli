from local_llm_cli.backends.base import LLMBackend, QueryResult
from local_llm_cli.batch import process_batch


class MockBackend(LLMBackend):
    def __init__(self) -> None:
        self.model_name = "mock-model"

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> str:
        return f"Response to: {prompt}"

    def generate_batch(
        self,
        prompts: list[str],
        system_prompt: str | None = None,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> list[str]:
        return [self.generate(p, system_prompt) for p in prompts]


class TestProcessBatch:
    def test_basic_batch(self) -> None:
        backend = MockBackend()
        queries = [("q1", "What is Python?"), ("q2", "What is 2+2?")]
        results = process_batch(backend, queries)

        assert len(results) == 2
        assert results[0].request_id == "q1"
        assert results[0].query == "What is Python?"
        assert results[0].response == "Response to: What is Python?"
        assert results[0].model == "mock-model"
        assert results[1].request_id == "q2"

    def test_empty_batch(self) -> None:
        backend = MockBackend()
        results = process_batch(backend, [])
        assert results == []

    def test_auto_ids(self) -> None:
        backend = MockBackend()
        queries = [("q_1", "Hello"), (None, "World")]
        results = process_batch(backend, queries)
        assert results[0].request_id == "q_1"
        assert results[1].request_id is None
