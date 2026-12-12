"""Pluggable LLM provider interfaces for Phase 7 NLP rule and search interpretation."""

from typing import Any, Protocol


class LLMUnavailableError(RuntimeError):
    """Raised when an external/local LLM endpoint is unavailable."""


class LLMProvider(Protocol):
    """Protocol for Qwen3 / OpenAI-compatible NLP providers."""

    name: str

    def is_available(self) -> bool: ...

    async def interpret_rule_json(
        self, prompt: str, context: dict[str, Any]
    ) -> dict[str, Any]: ...

    async def interpret_search_json(
        self, query: str, context: dict[str, Any]
    ) -> dict[str, Any]: ...
