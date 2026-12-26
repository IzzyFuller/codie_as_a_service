"""Unit tests for phase definitions."""

import json
from unittest.mock import Mock

import jsonschema
import pytest

from codie_as_a_service.core.phase_models import (
    HydratedIdentity,
    SessionContext,
)
from codie_as_a_service.services.phases import (
    FormatPhaseDefinition,
    TextLLMPhaseDefinition,
)

# Shape of a client's pydantic model_json_schema(): $defs, $ref, enum, defaults
SECTION_SCHEMA = {
    "$defs": {
        "Section": {"enum": ["opening", "close"], "title": "Section", "type": "string"}
    },
    "properties": {
        "section": {"$ref": "#/$defs/Section"},
        "content": {"title": "Content", "type": "string"},
        "confidence_level": {"default": 0.95, "type": "number"},
    },
    "required": ["section", "content"],
    "title": "SectionScript",
    "type": "object",
}


class TestTextLLMPhaseDefinition:
    """Tests for TextLLMPhaseDefinition behavior."""

    def _make_context(self, iteration: int = 0) -> SessionContext:
        """Build a minimal SessionContext for phase testing."""
        return SessionContext(
            session_id="test-session",
            agent_id="test-agent",
            instruction="test instruction",
            frame="test frame",
            iteration=iteration,
        )

    def test_skip_on_retry_skips_llm_call_on_subsequent_iterations(self):
        """
        Given: A phase with skip_on_retry=True
        When: execute() is called with iteration > 0
        Then: LLM is NOT called and context is unchanged
        """
        mock_llm = Mock()
        phase = TextLLMPhaseDefinition(
            name="hydrate",
            llm=mock_llm,
            system_prompt="test prompt",
            output_schema=HydratedIdentity,
            skip_on_retry=True,
        )

        context = self._make_context(iteration=1)
        original_summary = context.identity_summary

        phase.execute(context)

        mock_llm.call.assert_not_called()
        assert context.identity_summary == original_summary

    def test_skip_on_retry_runs_normally_on_first_iteration(self):
        """
        Given: A phase with skip_on_retry=True
        When: execute() is called with iteration=0
        Then: LLM IS called normally
        """
        mock_llm = Mock()
        mock_llm.call.return_value = "Identity summary from LLM."
        phase = TextLLMPhaseDefinition(
            name="hydrate",
            llm=mock_llm,
            system_prompt="test prompt",
            output_schema=HydratedIdentity,
            skip_on_retry=True,
        )

        context = self._make_context(iteration=0)

        phase.execute(context)

        mock_llm.call.assert_called_once()
        assert context.identity_summary == "Identity summary from LLM."

    def test_phase_without_skip_on_retry_runs_on_all_iterations(self):
        """
        Given: A phase with skip_on_retry=False (default)
        When: execute() is called with iteration > 0
        Then: LLM IS called
        """
        mock_llm = Mock()
        mock_llm.call.return_value = "Processed text."
        phase = TextLLMPhaseDefinition(
            name="process",
            llm=mock_llm,
            system_prompt="test prompt",
            output_schema=HydratedIdentity,
        )

        context = self._make_context(iteration=2)

        phase.execute(context)

        mock_llm.call.assert_called_once()


class TestFormatPhaseDefinition:
    """Tests for FormatPhaseDefinition behavior."""

    def _make_context(self, output_format: dict | None) -> SessionContext:
        """Build a SessionContext as PROCESS leaves it."""
        return SessionContext(
            session_id="test-session",
            agent_id="test-agent",
            instruction="Write the opening section",
            frame="test frame",
            response="Welcome, everyone.",
            done=True,
            output_format=output_format,
        )

    def _make_phase(self, llm_output: str) -> tuple[FormatPhaseDefinition, Mock]:
        mock_llm = Mock()
        mock_llm.call.return_value = llm_output
        phase = FormatPhaseDefinition(
            name="format", llm=mock_llm, system_prompt="format prompt"
        )
        return phase, mock_llm

    def test_skips_without_output_format(self):
        """
        Given: A request without output_format
        When: execute() is called
        Then: LLM is NOT called and context.output stays None
        """
        phase, mock_llm = self._make_phase("unused")
        context = self._make_context(output_format=None)

        phase.execute(context)

        mock_llm.call.assert_not_called()
        assert context.output is None

    def test_writes_schema_conforming_json_to_output(self):
        """
        Given: A request with a $ref/enum schema and an LLM returning conforming JSON
        When: execute() is called
        Then: context.output is that JSON, response is untouched
        """
        phase, _ = self._make_phase(
            '\n{"section": "opening", "content": "Welcome, everyone."}\n'
        )
        context = self._make_context(output_format=SECTION_SCHEMA)

        phase.execute(context)

        assert json.loads(context.output) == {
            "section": "opening",
            "content": "Welcome, everyone.",
        }
        assert context.response == "Welcome, everyone."
        assert context.conversation_history == [f"FORMAT: {context.output}"]

    def test_prompts_with_schema_instruction_and_response(self):
        """
        Given: A request with output_format
        When: execute() is called
        Then: The schema is in the system prompt; instruction and response
              are in the user message
        """
        phase, mock_llm = self._make_phase(
            '{"section": "opening", "content": "Welcome, everyone."}'
        )
        context = self._make_context(output_format=SECTION_SCHEMA)

        phase.execute(context)

        kwargs = mock_llm.call.call_args.kwargs
        assert kwargs["system_prompt"].startswith("format prompt")
        assert json.dumps(SECTION_SCHEMA) in kwargs["system_prompt"]
        content = kwargs["messages"][0].content
        assert "Write the opening section" in content
        assert "Welcome, everyone." in content

    def test_hands_the_client_schema_to_the_llm_unchanged(self):
        """
        Given: A request with output_format
        When: execute() is called
        Then: The adapter receives the client's raw schema, to constrain with
              if it can
        """
        phase, mock_llm = self._make_phase(
            '{"section": "opening", "content": "Welcome, everyone."}'
        )
        context = self._make_context(output_format=SECTION_SCHEMA)

        phase.execute(context)

        assert mock_llm.call.call_args.kwargs["json_schema"] == SECTION_SCHEMA

    def test_raises_on_non_json_output(self):
        """
        Given: The LLM returns text that is not JSON
        When: execute() is called
        Then: It raises and leaves context.output unset
        """
        phase, _ = self._make_phase("Sure! Here is your JSON.")
        context = self._make_context(output_format=SECTION_SCHEMA)

        with pytest.raises(json.JSONDecodeError):
            phase.execute(context)
        assert context.output is None

    def test_raises_on_output_violating_schema(self):
        """
        Given: The LLM returns JSON with an enum value the schema disallows
        When: execute() is called
        Then: It raises jsonschema.ValidationError and leaves context.output unset
        """
        phase, _ = self._make_phase('{"section": "middle", "content": "Hi"}')
        context = self._make_context(output_format=SECTION_SCHEMA)

        with pytest.raises(jsonschema.ValidationError, match="middle"):
            phase.execute(context)
        assert context.output is None

    def test_output_format_is_not_persisted(self):
        """
        Given: A context carrying output_format
        When: The context is serialized (as SYNTHESIZE does)
        Then: The schema is excluded but the output is kept
        """
        context = self._make_context(output_format=SECTION_SCHEMA)
        context.output = "{}"

        dumped = json.loads(context.model_dump_json())

        assert "output_format" not in dumped
        assert dumped["output"] == "{}"
