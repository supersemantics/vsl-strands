"""A governance spec (vsl-core 0.5's vsl-governance.yaml) drives VSLToolGate:
Specification.compile() hands a decision point's gates to StrandsAdapter, and a
real Strands Agent runs them before the tool whose name is the decision point.

Uses vsl-core's own refund example spec (tests/spec/, copied unchanged).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("strands")

from strands import Agent, tool  # noqa: E402

from vsl_core.exceptions import InvariantViolation  # noqa: E402
from vsl_core.ledger import Enforcement, VerbaLedger  # noqa: E402
from vsl_core.spec import build_spec  # noqa: E402

from vsl_strands import StrandsAdapter, VSLGateDenied, VSLToolGate  # noqa: E402

from .test_real_agent import ScriptedModel  # noqa: E402

SPEC_DIR = Path(__file__).parent / "spec"


@pytest.fixture(scope="module")
def spec():
    sys.path.insert(0, str(SPEC_DIR))  # so the spec's "refund_rules:..." names import
    try:
        yield build_spec(SPEC_DIR / "refund-agent.yaml")
    finally:
        sys.path.remove(str(SPEC_DIR))


def _run(spec, arguments: dict, decision_id: str):
    ledger = VerbaLedger()
    executed: list[dict] = []

    @tool
    def issue_refund(amount: float, customer_history: list[float]) -> str:
        """Issue a refund."""
        executed.append({"amount": amount})
        ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=decision_id)
        return "ok"

    gates = spec.compile(StrandsAdapter(identity_key="refund-agent"), "issue_refund",
                         ledger=ledger, decision_id=decision_id)
    agent = Agent(model=ScriptedModel([("issue_refund", arguments)]), tools=[issue_refund],
                  interventions=[VSLToolGate({"issue_refund": gates})], callback_handler=None)
    return agent, ledger, executed, [name for name, _ in gates]


def test_spec_gates_run_in_spec_order(spec):
    _, _, _, names = _run(spec, {}, "d0")
    assert names == ["refund-cap", "refund-within-history"]


def test_allowed_by_every_spec_gate(spec):
    agent, ledger, executed, _ = _run(spec, {"amount": 60, "customer_history": [40, 80]}, "d1")
    agent("refund")
    assert executed == [{"amount": 60}]
    assert ledger.enforcement("d1") == Enforcement.BEFORE_ACTION
    assert [e.payload["allowed"] for e in ledger.store.all_entries() if "allowed" in e.payload] == [True, True]


def test_denied_by_the_spec_pre_node(spec):
    agent, ledger, executed, _ = _run(spec, {"amount": 100, "customer_history": [40, 80]}, "d2")
    with pytest.raises(VSLGateDenied) as info:
        agent("refund")
    assert executed == []
    assert not isinstance(info.value.denial, InvariantViolation)
    assert ledger.enforcement("d2") == Enforcement.BEFORE_ACTION


def test_blocked_by_the_spec_invariant(spec):
    agent, ledger, executed, _ = _run(spec, {"amount": 600, "customer_history": [400]}, "d3")
    with pytest.raises(VSLGateDenied) as info:
        agent("refund")
    assert executed == []
    assert isinstance(info.value.denial, InvariantViolation)
    assert info.value.denial.invariant_name == "refund-cap"
    assert [e.payload["allowed"] for e in ledger.store.all_entries() if "allowed" in e.payload] == [False]
