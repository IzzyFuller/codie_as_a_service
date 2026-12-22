"""Behaviour every LLM adapter shares, run against each parameterized adapter."""

from pydantic import BaseModel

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
