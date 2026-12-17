"""Unit tests for SubQAdapter's translation to the Chat Completions format."""

from unittest.mock import MagicMock, patch

from pydantic import BaseModel

from codie_as_a_service.adapters.llm.subq_adapter import SubQAdapter
from codie_as_a_service.core.models import Message, ToolDefinition


class Verdict(BaseModel):
    escalate: bool


def make_adapter(return_text: str = "ok") -> SubQAdapter:
    with patch("codie_as_a_service.adapters.llm.subq_adapter.openai"):
        adapter = SubQAdapter(api_key="test-key")
    adapter._create_completion = MagicMock(return_value=return_text)
    return adapter


def test_system_prompt_leads_and_domain_system_messages_are_dropped():
    adapter = make_adapter()

    adapter.call(
        messages=[
            Message(role="system", content="ignored"),
            Message(role="user", content="hi"),
        ],
        system_prompt="You are Codie.",
    )

    sent = adapter._create_completion.call_args.kwargs["messages"]
    assert sent == [
        {"role": "system", "content": "You are Codie."},
        {"role": "user", "content": "hi"},
    ]


def test_tools_are_sent_in_openai_function_format():
    adapter = make_adapter()
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}

    adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        tools=[
            ToolDefinition(name="search", description="Search", input_schema=schema)
        ],
    )

    assert adapter._create_completion.call_args.kwargs["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search",
                "parameters": schema,
            },
        }
    ]


def test_output_model_is_validated_from_response_json():
    adapter = make_adapter('{"escalate": true}')

    result = adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        output_model=Verdict,
    )

    assert result == Verdict(escalate=True)
