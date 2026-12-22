"""Unit tests for LocalLLMAdapter's translation to the SmolLM3 chat template."""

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
