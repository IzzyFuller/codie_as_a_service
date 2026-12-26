"""Behaviour every LLM adapter shares, run against each parameterized adapter."""

import json

from pydantic import BaseModel

from codie_as_a_service.adapters.llm.local_llm_adapter import LocalLLMAdapter
from codie_as_a_service.core.models import Message
from tests.conftest import get_llm_mock


class Verdict(BaseModel):
    escalate: bool


def test_output_model_is_validated_from_response_json(llm_adapter):
    get_llm_mock(llm_adapter).return_value = '{"escalate": true}'

    result = llm_adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        output_model=Verdict,
    )

    assert result == Verdict(escalate=True)


def test_only_the_local_adapter_passes_json_schema_to_its_backend(llm_adapter):
    mock = get_llm_mock(llm_adapter)
    mock.return_value = '{"unique_field": 1}'
    schema = {"type": "object", "properties": {"unique_field": {"type": "integer"}}}

    result = llm_adapter.call(
        messages=[Message(role="user", content="hi")],
        system_prompt="s",
        json_schema=schema,
    )

    assert result == '{"unique_field": 1}'
    if isinstance(llm_adapter, LocalLLMAdapter):
        assert mock.call_args.kwargs["json_schema"] == schema
    else:
        assert "unique_field" not in json.dumps(
            [mock.call_args.args, mock.call_args.kwargs]
        )
