"""Unit tests for LocalLLMAdapter's chat template, schema constraint and limits."""

import copy

import pytest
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
