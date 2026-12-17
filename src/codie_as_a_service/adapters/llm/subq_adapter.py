"""
Adapter for SubQ Savant as LLM backend.

SubQ Savant exposes an OpenAI-compatible Chat Completions API at
https://api.subq.ai/v1, so this adapter uses the openai Python SDK
pointed at that base URL. Follows the same mockable-boundary pattern
as AnthropicAPIAdapter, ClaudeCliAdapter and LocalLLMAdapter.
"""

import logging
from typing import Any

import openai
from pydantic import BaseModel

from codie_as_a_service.core.models import (
    Message,
    ToolDefinition,
)


logger = logging.getLogger(__name__)


class SubQAdapter:
    """
    Adapter for SubQ Savant via its OpenAI-compatible Chat Completions API.

    _create_completion() is the mockable boundary (like _create_message
    in AnthropicAPIAdapter). Returns plain text.
    """

    BASE_URL = "https://api.subq.ai/v1"
    DEFAULT_MAX_TOKENS = 4096

    def __init__(self, api_key: str, model: str = "subq-savant-latest"):
        """
        Initialize adapter with SubQ API credentials.

        Args:
            api_key: SubQ API key
            model: Model identifier (default: subq-savant-latest)
        """
        self._client = openai.OpenAI(api_key=api_key, base_url=self.BASE_URL)
        self._model = model

    def call(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[ToolDefinition] | None = None,
        output_model: type[BaseModel] | None = None,
        max_new_tokens: int | None = None,
    ) -> BaseModel | str:
        """
        Call SubQ Savant with messages and optional structured output.

        Args:
            messages: Conversation history in domain format
            system_prompt: System prompt for the agent
            tools: Optional tool definitions (converted to OpenAI function format)
            output_model: Optional Pydantic model for structured output
            max_new_tokens: Max tokens to generate (default: 4096)

        Returns:
            Validated Pydantic model when output_model is given, plain text otherwise
        """
        api_messages = self._prepare_messages(messages, system_prompt)
        api_tools = self._convert_tools(tools) if tools else None
        effective_max_tokens = max_new_tokens or self.DEFAULT_MAX_TOKENS

        logger.info(
            "Calling SubQ API (model=%s, messages=%d, max_tokens=%d)",
            self._model,
            len(api_messages),
            effective_max_tokens,
        )

        text = self._create_completion(
            messages=api_messages,
            max_tokens=effective_max_tokens,
            tools=api_tools,
        )

        logger.info("SubQ API returned %d chars", len(text))
        logger.debug("Result: %.500s", text)

        if output_model is not None:
            return output_model.model_validate_json(text)
        return text

    def _create_completion(  # pragma: no cover
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> str:
        """
        Call SubQ Chat Completions and return text response.

        This method is mocked in tests -- actual API call not exercised.

        Args:
            messages: Messages in OpenAI Chat Completions format
            max_tokens: Maximum tokens to generate
            tools: Optional tool definitions in OpenAI function format

        Returns:
            Response text from the first choice
        """
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        response = self._client.chat.completions.create(**kwargs)

        message = response.choices[0].message
        if message.tool_calls:
            logger.warning(
                "Tool calls in response (%s) -- skipping. "
                "Tool execution is not handled by this adapter.",
                ", ".join(call.function.name for call in message.tool_calls),
            )
        return message.content or ""

    def _prepare_messages(
        self, messages: list[Message], system_prompt: str
    ) -> list[dict[str, str]]:
        """Convert domain messages to Chat Completions format.

        The system prompt leads as a system message. Domain system
        messages are dropped, matching AnthropicAPIAdapter, where the
        system prompt parameter is the single source of system context.
        """
        api_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            if msg.role == "system":
                continue
            api_messages.append({"role": msg.role, "content": msg.content})
        return api_messages

    def _convert_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Convert domain ToolDefinitions to OpenAI function-tool format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in tools
        ]
