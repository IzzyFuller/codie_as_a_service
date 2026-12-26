"""Unit tests for AnthropicAPIAdapter's translation to the Messages API format."""

from unittest.mock import MagicMock, patch

from codie_as_a_service.adapters.llm.anthropic_adapter import AnthropicAPIAdapter
from codie_as_a_service.core.models import Message, ToolDefinition


def make_adapter() -> AnthropicAPIAdapter:
    with patch("codie_as_a_service.adapters.llm.anthropic_adapter.anthropic"):
        adapter = AnthropicAPIAdapter(api_key="test-key")
    adapter._create_message = MagicMock(return_value="ok")
    return adapter


def test_domain_system_messages_are_dropped_in_favour_of_system_prompt():
    adapter = make_adapter()

    adapter.call(
        messages=[
            Message(role="system", content="ignored"),
            Message(role="user", content="hi"),
        ],
        system_prompt="You are Codie.",
    )

    kwargs = adapter._create_message.call_args.kwargs
    assert kwargs["system_prompt"] == "You are Codie."
    assert kwargs["messages"] == [{"role": "user", "content": "hi"}]


def test_tools_are_sent_in_anthropic_input_schema_format():
    adapter = make_adapter()
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}

    adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        tools=[
            ToolDefinition(name="search", description="Search", input_schema=schema)
        ],
    )

    assert adapter._create_message.call_args.kwargs["tools"] == [
        {"name": "search", "description": "Search", "input_schema": schema}
    ]
