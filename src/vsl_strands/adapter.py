"""StrandsAdapter: a VSLAdapter conformant with vsl-core's conformance contract,
intended for use with Strands Agents (strands-agents).

Strands calls an Intervention handler's before_tool_call() before any tool side
effect fires. VSLToolGate (see integration.py) uses that hook to call compiled
gates, preserving F1 pre-commitment.

This module is framework-agnostic -- it never imports strands. The compiled gate
it returns is the same async callable vsl-core's own PlainPythonReferenceAdapter
produces. The only Strands-specific logic lives in integration.py.
"""

from __future__ import annotations

import warnings
from typing import Any

from vsl_core import require_bool
from vsl_core.conformance.protocol import CompiledGate
from vsl_core.constructs import Fallback, Invariant, PreNode
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation

_DEFAULT_FALLBACK = Fallback()


def _asks_for_retries(fallback: Fallback) -> bool:
    """True when a non-default Fallback asks for behaviour VSLToolGate doesn't
    give. One that denies at once (AUTOMATION_DENIED, or no retries) is exactly
    what VSLToolGate does, so it needs no warning."""
    if fallback == _DEFAULT_FALLBACK:
        return False
    return fallback.on_failure != "AUTOMATION_DENIED" and fallback.max_retries > 0


class StrandsAdapter:
    """VSLAdapter for Strands Agents.

    Compiles PreNode/Invariant into callable gates for use inside a VSLToolGate
    registered on an Agent (``Agent(interventions=[...])``, see integration.py),
    or for direct inline calls before any guarded action runs.
    """

    def __init__(self, *, identity_key: str = "vsl-strands") -> None:
        """`identity_key` is recorded on every denial this adapter's gates raise;
        pass the agent's own identity so a denial says which agent it stopped."""
        if not identity_key:
            raise ValueError("identity_key must be a non-empty string.")
        self.identity_key = identity_key

    def compile_pre_node(self, pre_node: PreNode) -> CompiledGate:
        if _asks_for_retries(pre_node.fallback):
            warnings.warn(
                f"PreNode '{pre_node.name}' sets a non-default Fallback "
                f"({pre_node.fallback!r}), but VSLToolGate does not consume "
                "Fallback -- a denial is acted on once, immediately, with no retry loop. "
                "Implement retry behavior yourself around the compiled gate if needed.",
                stacklevel=2,
            )
        identity_key = self.identity_key

        async def gate(candidate_input: Any) -> None:
            estimate = await pre_node.monitor(candidate_input)
            if not estimate.sufficient(pre_node.gamma_threshold):
                raise AutomationDeniedException(
                    reason=f"Pre-node '{pre_node.name}' insufficient Gamma",
                    identity_key=identity_key,
                )

        return gate

    def compile_invariant(self, invariant: Invariant) -> CompiledGate:
        identity_key = self.identity_key

        async def gate(candidate_input: Any) -> None:
            holds = require_bool(
                await invariant.rule(candidate_input), f"Invariant {invariant.name!r} rule"
            )
            if not holds:
                reason = f"Invariant '{invariant.name}' violated"
                terminal_state_name = (
                    invariant.on_violation.name if invariant.on_violation is not None else None
                )
                if terminal_state_name is not None:
                    reason += f" -- entering terminal state '{terminal_state_name}'"
                raise InvariantViolation(
                    reason=reason,
                    identity_key=identity_key,
                    invariant_name=invariant.name,
                    terminal_state_name=terminal_state_name,
                )

        return gate
