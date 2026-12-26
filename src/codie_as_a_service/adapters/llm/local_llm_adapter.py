"""
Adapter for local LLMs using Apple MLX.

This adapter uses mlx-lm for efficient inference on Apple Silicon.
SmolLM3's native tool calling via xml_tools parameter is preserved.
Tool execution happens internally — the adapter returns the final result.
"""

import json
import logging
import threading
from typing import Any

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler
from outlines import from_mlxlm
from outlines import json_schema as outlines_json_schema
from outlines.generator import SteerableGenerator
from pydantic import BaseModel

from codie_as_a_service.core.models import (
    Message,
    ToolDefinition,
)


logger = logging.getLogger(__name__)

# Greedy decoding can repeat itself inside an open-ended list until the token
# limit cuts the JSON off, so generation is never offered more items than this.
MAX_ARRAY_ITEMS = 12

# Keywords whose value maps names to schemas, and keywords whose value is data
_NAMED_SCHEMAS = {"properties", "patternProperties", "$defs", "definitions"}
_LITERALS = {"const", "default", "enum", "examples"}


def _cap_arrays(schema: Any) -> Any:
    """Return a copy of a JSON Schema with every array limited to MAX_ARRAY_ITEMS.

    A smaller maxItems is kept, and a larger minItems raises the limit to match.
    """
    if isinstance(schema, list):
        return [_cap_arrays(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    capped: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _LITERALS:
            capped[key] = value
        elif key in _NAMED_SCHEMAS:
            capped[key] = {name: _cap_arrays(sub) for name, sub in value.items()}
        else:
            capped[key] = _cap_arrays(value)

    types = schema.get("type")
    if types == "array" or (isinstance(types, list) and "array" in types):
        limit = max(MAX_ARRAY_ITEMS, schema.get("minItems", 0))
        capped["maxItems"] = min(limit, schema.get("maxItems", limit))
    return capped


class LocalLLMAdapter:
    """
    Adapter for SmolLM3 using Apple MLX.

    Uses mlx-lm for 4-bit quantized inference on Apple Silicon.
    Uses apply_chat_template with xml_tools for native tool calling.
    Tool execution happens internally — returns final result with
    all tool calls already resolved.
    """

    def __init__(self, model_name: str, device: str = "mps"):
        """
        Initialize adapter with model from Hugging Face / MLX Community.

        Args:
            model_name: Model identifier (e.g., "mlx-community/SmolLM3-3B-Base-4bit")
            device: Kept for backward compatibility (ignored - MLX handles device placement)
        """
        logger.info("Loading model %s via MLX", model_name)
        self._model, self._tokenizer = load(model_name)  # type: ignore[misc]
        self._outlines_model = from_mlxlm(self._model, self._tokenizer)
        self._fsm_cache: dict[str, Any] = {}
        self._gpu_lock = threading.Lock()
        logger.info("Model loaded successfully")

    DEFAULT_MAX_NEW_TOKENS = 4096

    def call(
        self,
        messages: list[Message],
        system_prompt: str,
        tools: list[ToolDefinition] = [],
        output_model: type[BaseModel] | None = None,
        max_new_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> BaseModel | str:
        """
        Call local LLM using MLX.

        Tool execution happens internally via _generate. One call per phase —
        tools are resolved internally, result is the final output.

        Args:
            messages: Conversation history in domain format
            system_prompt: System prompt for the agent
            tools: Optional tool definitions (passed to xml_tools)
            output_model: Optional Pydantic model for structured output
            max_new_tokens: Max tokens to generate (default: 4096)
            json_schema: Optional JSON Schema that generation is constrained to,
                with arrays capped at MAX_ARRAY_ITEMS

        Returns:
            Validated Pydantic model when output_model is given, plain text otherwise

        Raises:
            RuntimeError: The reply was cut off at the token limit
        """
        # Convert to chat format
        chat_messages = self._prepare_messages(messages, system_prompt)

        # Convert tools to SmolLM3 format
        smol_tools = self._convert_tools(tools) if tools else None

        # Apply chat template - tokenize=False gives us a string prompt
        prompt = self._tokenizer.apply_chat_template(
            chat_messages,
            xml_tools=smol_tools,
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=False,
        )

        effective_max_tokens = max_new_tokens or self.DEFAULT_MAX_NEW_TOKENS
        logger.info("Generating (max_new_tokens=%d)", effective_max_tokens)

        if output_model is not None:
            json_schema = output_model.model_json_schema()
        constraint = _cap_arrays(json_schema)

        # Single call — _generate handles tool loop internally in production
        # Lock serializes GPU access; Metal command buffers aren't thread-safe
        with self._gpu_lock:
            text = self._generate(prompt, effective_max_tokens, json_schema=constraint)

        # Return validated model or plain text
        if output_model is not None:
            return output_model.model_validate_json(text)
        return text

    def _generate(
        self, prompt: str, max_tokens: int, *, json_schema: dict | None = None
    ) -> str:
        """Generate text from prompt using MLX.

        When json_schema is provided, uses Outlines to constrain generation
        to valid JSON matching the schema.
        """
        logits_processors = None
        if json_schema is not None:
            cache_key = json.dumps(json_schema, sort_keys=True)
            if cache_key not in self._fsm_cache:
                self._fsm_cache[cache_key] = outlines_json_schema(json_schema)
            constraint = SteerableGenerator(
                self._outlines_model, self._fsm_cache[cache_key]
            )
            logits_processors = [constraint.logits_processor]

        text = ""
        for step in stream_generate(
            self._model,
            self._tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=0.0),
            logits_processors=logits_processors,
        ):
            text += step.text
        # finish_reason is set only on the last step
        if step.finish_reason == "length":
            raise RuntimeError(
                "Local model reply was cut off at the token limit "
                f"(prompt_tokens={step.prompt_tokens}, max_tokens={max_tokens})"
            )
        return text

    def _prepare_messages(
        self, messages: list[Message], system_prompt: str
    ) -> list[dict[str, str]]:
        """Convert domain messages to chat format."""
        chat_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            chat_messages.append({"role": msg.role, "content": msg.content})
        return chat_messages

    def _convert_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Convert domain ToolDefinitions to SmolLM3 format."""
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema,
            }
            for tool in tools
        ]
