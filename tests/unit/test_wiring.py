"""Unit tests for wiring module."""

from unittest.mock import MagicMock, Mock, patch

import pytest

from codie_as_a_service.adapters.llm.anthropic_adapter import AnthropicAPIAdapter
from codie_as_a_service.adapters.llm.claude_cli_adapter import ClaudeCliAdapter
from codie_as_a_service.adapters.llm.local_llm_adapter import LocalLLMAdapter
from codie_as_a_service.adapters.llm.subq_adapter import SubQAdapter
from codie_as_a_service.services.wiring import (
    build_llm_adapter,
    build_orchestrator_phases,
    get_mcp_tool_definitions,
)


class TestBuildLLMAdapter:
    """Tests for build_llm_adapter function."""

    def test_claude_cli(self):
        """
        Given: LLM_ADAPTER is claude_cli
        When: build_llm_adapter is called
        Then: A ClaudeCliAdapter is returned
        """
        assert isinstance(build_llm_adapter("claude_cli"), ClaudeCliAdapter)

    def test_local_reads_model_name(self, monkeypatch):
        """
        Given: LLM_ADAPTER is local and MODEL_NAME is set
        When: build_llm_adapter is called
        Then: A LocalLLMAdapter is returned, loaded from MODEL_NAME
        """
        monkeypatch.setenv("MODEL_NAME", "test-model")
        with (
            patch(
                "codie_as_a_service.adapters.llm.local_llm_adapter.load",
                return_value=(MagicMock(), MagicMock()),
            ) as mock_load,
            patch("codie_as_a_service.adapters.llm.local_llm_adapter.from_mlxlm"),
        ):
            adapter = build_llm_adapter("local")

        assert isinstance(adapter, LocalLLMAdapter)
        mock_load.assert_called_once_with("test-model")

    def test_anthropic_defaults_model(self, monkeypatch):
        """
        Given: LLM_ADAPTER is anthropic, ANTHROPIC_API_KEY set, ANTHROPIC_MODEL unset
        When: build_llm_adapter is called
        Then: An AnthropicAPIAdapter on the default model is returned
        """
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
        with patch("codie_as_a_service.adapters.llm.anthropic_adapter.anthropic"):
            adapter = build_llm_adapter("anthropic")

        assert isinstance(adapter, AnthropicAPIAdapter)
        assert adapter._model == "claude-sonnet-4-20250514"

    def test_subq_defaults_model(self, monkeypatch):
        """
        Given: LLM_ADAPTER is subq, SUBQ_API_KEY set, SUBQ_MODEL unset
        When: build_llm_adapter is called
        Then: A SubQAdapter on subq-savant-latest is returned
        """
        monkeypatch.setenv("SUBQ_API_KEY", "test-key")
        monkeypatch.delenv("SUBQ_MODEL", raising=False)
        with patch("codie_as_a_service.adapters.llm.subq_adapter.openai"):
            adapter = build_llm_adapter("subq")

        assert isinstance(adapter, SubQAdapter)
        assert adapter._model == "subq-savant-latest"

    def test_subq_reads_model_override(self, monkeypatch):
        """
        Given: LLM_ADAPTER is subq and SUBQ_MODEL is set
        When: build_llm_adapter is called
        Then: The SubQAdapter uses SUBQ_MODEL
        """
        monkeypatch.setenv("SUBQ_API_KEY", "test-key")
        monkeypatch.setenv("SUBQ_MODEL", "subq-savant-other")
        with patch("codie_as_a_service.adapters.llm.subq_adapter.openai"):
            adapter = build_llm_adapter("subq")

        assert adapter._model == "subq-savant-other"

    def test_subq_requires_api_key(self, monkeypatch):
        """
        Given: LLM_ADAPTER is subq and SUBQ_API_KEY is unset
        When: build_llm_adapter is called
        Then: It fails fast with KeyError
        """
        monkeypatch.delenv("SUBQ_API_KEY", raising=False)
        with pytest.raises(KeyError, match="SUBQ_API_KEY"):
            build_llm_adapter("subq")

    def test_unknown_type_raises(self):
        """
        Given: LLM_ADAPTER names no known adapter
        When: build_llm_adapter is called
        Then: It raises ValueError naming the bad value
        """
        with pytest.raises(ValueError, match="Unknown LLM_ADAPTER: bogus"):
            build_llm_adapter("bogus")


class TestBuildOrchestratorPhases:
    """Tests for build_orchestrator_phases function."""

    @pytest.fixture
    def mock_prompt_adapter(self):
        """Mock prompt adapter."""
        adapter = Mock()
        adapter.get_prompt.return_value = "test prompt"
        return adapter

    @pytest.fixture
    def mock_llm(self):
        """Mock LLM adapter."""
        return Mock()

    @pytest.fixture
    def mock_memory(self):
        """Mock memory service."""
        return Mock()

    def test_build_all_phases(self, mock_prompt_adapter, mock_llm, mock_memory):
        """
        Given: phase_names includes all available phases
        When: build_orchestrator_phases is called
        Then: All phases are built and returned in correct order
        """
        phases, post_phases = build_orchestrator_phases(
            phase_names=["hydrate", "process"],
            prompt_adapter=mock_prompt_adapter,
            tools=[],
            llm=mock_llm,
            memory=mock_memory,
        )

        # Should have 2 main phases
        assert len(phases) == 2
        assert phases[0].name == "hydrate"
        assert phases[1].name == "process"

        # Should have 1 post phase (synthesize always included)
        assert len(post_phases) == 1
        assert post_phases[0].name == "synthesize"

    def test_build_subset_of_phases(self, mock_prompt_adapter, mock_llm, mock_memory):
        """
        Given: phase_names includes only a subset of phases
        When: build_orchestrator_phases is called
        Then: Only requested phases are built
        """
        phases, post_phases = build_orchestrator_phases(
            phase_names=["process"],
            prompt_adapter=mock_prompt_adapter,
            tools=[],
            llm=mock_llm,
            memory=mock_memory,
        )

        # Should have only 1 main phase
        assert len(phases) == 1
        assert phases[0].name == "process"

        # Post phases still included
        assert len(post_phases) == 1
        assert post_phases[0].name == "synthesize"

    def test_build_no_phases(self, mock_prompt_adapter, mock_llm, mock_memory):
        """
        Given: phase_names is empty
        When: build_orchestrator_phases is called
        Then: No main phases are built, but post_phases still included
        """
        phases, post_phases = build_orchestrator_phases(
            phase_names=[],
            prompt_adapter=mock_prompt_adapter,
            tools=[],
            llm=mock_llm,
            memory=mock_memory,
        )

        # Should have no main phases
        assert len(phases) == 0

        # Post phases still included
        assert len(post_phases) == 1
        assert post_phases[0].name == "synthesize"

    def test_format_is_a_post_phase_before_synthesize(
        self, mock_prompt_adapter, mock_llm, mock_memory
    ):
        """
        Given: phase_names includes format
        When: build_orchestrator_phases is called
        Then: FORMAT runs after the loop, before SYNTHESIZE persists the session
        """
        phases, post_phases = build_orchestrator_phases(
            phase_names=["hydrate", "process", "format"],
            prompt_adapter=mock_prompt_adapter,
            tools=[],
            llm=mock_llm,
            memory=mock_memory,
        )

        assert [phase.name for phase in phases] == ["hydrate", "process"]
        assert [phase.name for phase in post_phases] == ["format", "synthesize"]
        mock_prompt_adapter.get_prompt.assert_any_call("orchestrator_format")

    def test_build_phases_ignores_order(
        self, mock_prompt_adapter, mock_llm, mock_memory
    ):
        """
        Given: phase_names in non-standard order
        When: build_orchestrator_phases is called
        Then: Phases are built in hardcoded order (hydrate, process)
        """
        phases, _ = build_orchestrator_phases(
            phase_names=["process", "hydrate"],
            prompt_adapter=mock_prompt_adapter,
            tools=[],
            llm=mock_llm,
            memory=mock_memory,
        )

        # Implementation uses hardcoded order, not phase_names order
        assert len(phases) == 2
        assert phases[0].name == "hydrate"
        assert phases[1].name == "process"


class TestToolDefinitions:
    """Tests for tool definition factory functions."""

    def test_get_mcp_tool_definitions(self):
        """
        Given: No parameters needed
        When: get_mcp_tool_definitions is called
        Then: Returns cognitive-memory MCP tool definitions
        """
        tools = get_mcp_tool_definitions()

        assert len(tools) == 4
        tool_names = [tool.name for tool in tools]
        assert "list_entities" in tool_names
        assert "read_entity" in tool_names
        assert "write_entity" in tool_names
        assert "add_session_note" in tool_names
