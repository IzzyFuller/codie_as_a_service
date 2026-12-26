"""Unit tests for LocalLLMAdapter's chat template, schema constraint and limits."""

import copy
import json
from unittest.mock import MagicMock, patch

import pytest
from mlx_lm.generate import GenerationResponse
from pydantic import BaseModel

from codie_as_a_service.core.models import Message, ToolDefinition
from tests.conftest import create_local_llm_adapter


def test_tools_are_passed_to_chat_template_as_smollm3_xml_tools():
    adapter = create_local_llm_adapter()
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}

    adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        tools=[
            ToolDefinition(name="search", description="Search", input_schema=schema)
        ],
    )

    template_kwargs = adapter._tokenizer.apply_chat_template.call_args.kwargs
    assert template_kwargs["xml_tools"] == [
        {"name": "search", "description": "Search", "parameters": schema}
    ]


def constraint_for(schema: dict) -> dict:
    """Return the schema that generation is constrained to for a client schema."""
    adapter = create_local_llm_adapter()
    adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        json_schema=schema,
    )
    return adapter._generate.call_args.kwargs["json_schema"]


STRINGS = {"type": "array", "items": {"type": "string"}}
CAPPED_STRINGS = {**STRINGS, "maxItems": 12}


@pytest.mark.parametrize(
    ("limits", "expected_max"),
    [
        ({}, 12),
        ({"maxItems": 50}, 12),
        ({"maxItems": 3}, 3),
        ({"minItems": 2}, 12),
        ({"minItems": 20}, 20),
        ({"minItems": 20, "maxItems": 50}, 20),
    ],
)
def test_arrays_are_capped_at_12_unless_the_schema_needs_more(limits, expected_max):
    assert constraint_for({**STRINGS, **limits}) == {
        **STRINGS,
        **limits,
        "maxItems": expected_max,
    }


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"type": "object", "properties": {"tags": STRINGS}},
            {"type": "object", "properties": {"tags": CAPPED_STRINGS}},
        ),
        (
            {"$defs": {"Tags": STRINGS}, "$ref": "#/$defs/Tags"},
            {"$defs": {"Tags": CAPPED_STRINGS}, "$ref": "#/$defs/Tags"},
        ),
        (
            {"type": "array", "items": STRINGS},
            {"type": "array", "items": CAPPED_STRINGS, "maxItems": 12},
        ),
        (
            {"anyOf": [STRINGS, {"type": "null"}]},
            {"anyOf": [CAPPED_STRINGS, {"type": "null"}]},
        ),
        (
            {"type": ["array", "null"], "items": {"type": "string"}},
            {"type": ["array", "null"], "items": {"type": "string"}, "maxItems": 12},
        ),
    ],
    ids=["property", "defs", "array-of-arrays", "any-of", "nullable-type-list"],
)
def test_nested_arrays_are_capped(schema, expected):
    original = copy.deepcopy(schema)

    assert constraint_for(schema) == expected
    assert schema == original, "the client's schema must not be mutated"


def test_property_names_and_literal_values_are_not_mistaken_for_schemas():
    literal = {"type": "array"}
    schema = {
        "type": "object",
        "properties": {
            "default": STRINGS,
            "type": {"enum": [literal]},
            "kind": {"const": literal, "default": literal},
        },
    }

    properties = constraint_for(schema)["properties"]

    assert properties == {**schema["properties"], "default": CAPPED_STRINGS}


def test_output_model_arrays_are_capped_too():
    class Tags(BaseModel):
        tags: list[str]

    adapter = create_local_llm_adapter()
    adapter._generate.return_value = '{"tags": ["a"]}'

    adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        output_model=Tags,
    )

    constraint = adapter._generate.call_args.kwargs["json_schema"]
    assert constraint["properties"]["tags"]["maxItems"] == 12


ADAPTER_MODULE = "codie_as_a_service.adapters.llm.local_llm_adapter"


def generation(text: str, finish_reason: str | None) -> GenerationResponse:
    """Build one step of an mlx-lm generation stream."""
    return GenerationResponse(
        text=text,
        token=0,
        logprobs=None,
        from_draft=False,
        prompt_tokens=900,
        prompt_tps=1.0,
        generation_tokens=4096,
        generation_tps=1.0,
        peak_memory=1.0,
        finish_reason=finish_reason,
    )


def call_with_stream(
    steps: list[GenerationResponse], json_schema: dict | None = None
) -> tuple[str, MagicMock, MagicMock]:
    """Run adapter.call() with only mlx-lm and Outlines mocked."""
    adapter = create_local_llm_adapter()
    del adapter._generate  # uncover the real method
    with (
        patch(f"{ADAPTER_MODULE}.stream_generate", return_value=iter(steps)) as stream,
        patch(f"{ADAPTER_MODULE}.SteerableGenerator") as generator,
    ):
        text = adapter.call(
            messages=[Message(role="user", content="hi")],
            system_prompt="s",
            json_schema=json_schema,
        )
    return text, stream, generator


def test_streamed_text_is_joined_and_the_default_limit_is_4096():
    text, stream, generator = call_with_stream(
        [generation("hel", None), generation("lo", "stop")]
    )

    assert text == "hello"
    assert stream.call_args.kwargs["max_tokens"] == 4096
    assert stream.call_args.kwargs["logits_processors"] is None
    generator.assert_not_called()


def test_json_schema_becomes_the_logits_processor():
    _, stream, generator = call_with_stream([generation("[]", "stop")], STRINGS)

    constraint = generator.call_args.args[1]
    assert json.loads(constraint.schema) == CAPPED_STRINGS
    assert stream.call_args.kwargs["logits_processors"] == [
        generator.return_value.logits_processor
    ]


@pytest.mark.parametrize("json_schema", [None, STRINGS])
def test_reply_cut_off_at_the_token_limit_raises(json_schema):
    with pytest.raises(
        RuntimeError, match="cut off at the token limit.*max_tokens=4096"
    ):
        call_with_stream([generation('["cut o', "length")], json_schema)
