"""Unit tests for SubQAdapter's translation to and from the Chat Completions format."""

import logging
from unittest.mock import MagicMock, patch

import pytest
from openai.types.chat import ChatCompletion

from codie_as_a_service.adapters.llm.subq_adapter import SubQAdapter
from codie_as_a_service.core.models import Message, ToolDefinition


def make_adapter() -> SubQAdapter:
    with patch("codie_as_a_service.adapters.llm.subq_adapter.openai"):
        adapter = SubQAdapter(api_key="test-key")
    adapter._create_completion = MagicMock(return_value="ok")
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


def test_default_limit_exceeds_the_16000_subq_recommends_for_reasoning_models():
    adapter = make_adapter()

    adapter.call(messages=[Message(role="user", content="hi")], system_prompt="s")

    assert adapter._create_completion.call_args.kwargs["max_tokens"] > 16_000


SEARCH_CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "search", "arguments": "{}"},
}
USAGE = {
    "prompt_tokens": 900,
    "completion_tokens": 4096,
    "total_tokens": 4996,
    "completion_tokens_details": {"reasoning_tokens": 2600},
}


def call_with_completion(
    content: str | None,
    finish_reason: str,
    tool_calls: list[dict] | None = None,
    usage: dict | None = USAGE,
) -> str:
    """Run adapter.call() against a real SDK response object."""
    with patch("codie_as_a_service.adapters.llm.subq_adapter.openai"):
        adapter = SubQAdapter(api_key="test-key")
    adapter._client.chat.completions.create.return_value = (
        ChatCompletion.model_validate(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": "subq-savant-latest",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {
                            "role": "assistant",
                            "content": content,
                            "tool_calls": tool_calls,
                        },
                    }
                ],
                "usage": usage,
            }
        )
    )
    return adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        tools=[ToolDefinition(name="search", description="Search", input_schema={})],
        max_new_tokens=4096,
    )


def test_complete_reply_is_returned_and_its_token_usage_logged(caplog):
    with caplog.at_level(logging.INFO):
        assert call_with_completion("hello", "stop") == "hello"

    assert (
        "finish_reason=stop, prompt_tokens=900, completion_tokens=4096, "
        "reasoning_tokens=2600, max_tokens=4096"
    ) in caplog.text


def test_missing_usage_is_logged_as_unknown(caplog):
    with caplog.at_level(logging.INFO):
        assert call_with_completion("hello", "stop", usage=None) == "hello"

    assert "completion_tokens=None, reasoning_tokens=None" in caplog.text


@pytest.mark.parametrize("content", ['{"translation": "cut o', None])
def test_reply_cut_off_at_the_token_limit_raises_with_usage(content):
    with pytest.raises(
        RuntimeError,
        match="cut off.*completion_tokens=4096, reasoning_tokens=2600, max_tokens=4096",
    ):
        call_with_completion(content, "length")


@pytest.mark.parametrize("content", [None, "", "\n"])
def test_empty_reply_raises_with_usage(content):
    with pytest.raises(
        RuntimeError, match="no text.*finish_reason=stop.*max_tokens=4096"
    ):
        call_with_completion(content, "stop")


def test_reply_with_only_tool_calls_raises_naming_the_tools():
    with pytest.raises(RuntimeError, match="no text.*tool calls: search"):
        call_with_completion(None, "tool_calls", tool_calls=[SEARCH_CALL])


def test_text_alongside_tool_calls_is_returned_with_a_warning(caplog):
    result = call_with_completion("hello", "tool_calls", tool_calls=[SEARCH_CALL])

    assert result == "hello"
    assert "Tool calls in response (search) -- skipping" in caplog.text
