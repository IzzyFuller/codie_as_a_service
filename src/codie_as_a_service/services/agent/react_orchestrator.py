"""ReActOrchestrator - Multi-phase orchestration loop."""

import logging
import uuid
from typing import Any

from codie_as_a_service.core.phase_models import SessionContext
from codie_as_a_service.core.protocols import Phase
from codie_as_a_service.services.memory.memory_service import MemoryService

logger = logging.getLogger(__name__)


class ReActOrchestrator:
    """
    Multi-phase orchestration loop.

    Runs phases in sequence per iteration, checks for completion,
    loops back when not done. Each phase owns its own execution —
    the orchestrator just calls execute().
    """

    def __init__(
        self,
        memory: MemoryService,
        phases: list[Phase],
        post_phases: list[Phase] | None = None,
        max_outer_iterations: int = 3,
    ) -> None:
        self._memory = memory
        self._phases = phases
        self._post_phases = post_phases or []
        self._max_outer_iterations = max_outer_iterations

    def run(
        self,
        agent_id: str,
        instruction: str,
        session_id: str | None = None,
        output_format: dict[str, Any] | None = None,
    ) -> SessionContext:
        """
        Run the full orchestration loop.

        Returns the final SessionContext after all phases complete.
        When output_format (a JSON Schema) is given, the FORMAT post-phase
        writes conforming JSON to context.output.
        """
        session_id = session_id or str(uuid.uuid4())
        identity = self._memory.get_identity_context(agent_id=agent_id)

        context = SessionContext(
            session_id=session_id,
            agent_id=agent_id,
            instruction=instruction,
            frame=identity.frame,
            identity_summary=(
                f"Identity: {identity.me}\n"
                f"Context Anchors: {identity.context_anchors or ''}\n"
                f"Current Session: {identity.current_session or ''}"
            ),
            output_format=output_format,
        )

        for iteration in range(self._max_outer_iterations):
            context.iteration = iteration

            for phase in self._phases:
                phase.execute(context)

            if context.done:
                break

        for post_phase in self._post_phases:
            post_phase.execute(context)

        return context
