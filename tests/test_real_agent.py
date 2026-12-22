"""End-to-end through a real Strands Agent, no credentials: a scripted model asks
for a tool call, Strands' own event loop runs the intervention, and the tests
check what the tool, the model and the caller each see.

Skipped when strands is not installed.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("strands")

from strands import Agent, tool  # noqa: E402
from strands.hooks import BeforeToolCallEvent  # noqa: E402
from strands.models.model import Model  # noqa: E402

from vsl_core.constructs import Invariant, PreNode  # noqa: E402
from vsl_core.exceptions import InvariantViolation  # noqa: E402
from vsl_core.ledger import Enforcement, VerbaLedger  # noqa: E402
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate  # noqa: E402

from vsl_strands import StrandsAdapter, VSLGateDenied, VSLToolGate  # noqa: E402

REFUND_LIMIT = 500.0


class ScriptedModel(Model):
    """Asks for the scripted tool calls once, then says "done". Records every
    tool result it is handed."""

    def __init__(self, calls: list[tuple[str, dict]]):
        self.calls = calls
        self.model_calls = 0
        self.tool_results: list[dict] = []

    def update_config(self, **model_config):
        pass

    def get_config(self):
        return {}

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.model_calls += 1
        results = [c["toolResult"] for c in messages[-1]["content"] if "toolResult" in c]
        self.tool_results.extend(results)
        yield {"messageStart": {"role": "assistant"}}
        if results or not self.calls:
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "done"}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        for index, (name, arguments) in enumerate(self.calls):
            yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{self.model_calls}-{index}", "name": name}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(arguments)}}}}
            yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def _setup(amount: float, *, on_denial="abort", ledger: VerbaLedger | None = None, decision_id: str | None = None):
    executed: list[float] = []

    @tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        executed.append(amount)
        if ledger is not None:
            ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=decision_id)
        return f"REFUNDED {amount}"

    async def headroom(candidate) -> GammaEstimate:
        value = float(candidate.get("amount", 0.0))
        estimate = GammaEstimate(gamma_hat=REFUND_LIMIT / value if value > 0 else 0.0)
        if ledger is not None:
            ledger.write_gate_decision(
                identity_key="refund-agent",
                primitive_name="refund-within-policy",
                estimate=estimate,
                gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
                decision_id=decision_id,
            )
        return estimate

    gate = StrandsAdapter(identity_key="refund-agent").compile_pre_node(
        PreNode(name="refund-within-policy", description="Refunds stay inside the limit.", monitor=headroom)
    )
    model = ScriptedModel([("issue_refund", {"amount": amount})])
    agent = Agent(
        model=model,
        tools=[issue_refund],
        interventions=[VSLToolGate({"issue_refund": gate}, on_denial=on_denial)],
        callback_handler=None,
    )
    return agent, model, executed


def _result_text(tool_result: dict) -> str:
    return " ".join(c.get("text", "") for c in tool_result["content"])


def test_allowed_call_runs_the_tool():
    agent, model, executed = _setup(100.0)
    result = agent("refund")
    assert executed == [100.0]
    assert str(result).strip() == "done"
    assert model.tool_results[0]["status"] == "success"


def test_denied_call_aborts_the_run_and_never_runs_the_tool():
    agent, model, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied) as info:
        agent("refund")
    assert executed == []
    assert model.model_calls == 1  # the model was never handed a result to carry on from
    assert info.value.denial.identity_key == "refund-agent"
    assert info.value.tool_name == "issue_refund"


async def test_denied_call_aborts_invoke_async_too():
    agent, model, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied):
        await agent.invoke_async("refund")
    assert executed == []


async def test_denied_call_aborts_stream_async_too():
    agent, _, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied):
        async for _event in agent.stream_async("refund"):
            pass
    assert executed == []


def test_return_to_model_hands_the_model_an_error_and_the_run_continues():
    agent, model, executed = _setup(900.0, on_denial="return_to_model")
    result = agent("refund")
    assert executed == []
    assert str(result).strip() == "done"
    assert model.tool_results[0]["status"] == "error"
    assert "refund-within-policy" in _result_text(model.tool_results[0])


def test_agent_can_be_used_again_after_an_abort():
    agent, model, executed = _setup(900.0)
    with pytest.raises(VSLGateDenied):
        agent("refund")
    model.calls = []  # next turn: no tool call
    result = agent("anything else?")
    assert str(result).strip() == "done"
    assert executed == []


@pytest.mark.parametrize("amount, expected_executed", [(100.0, [100.0]), (900.0, [])])
def test_ledger_shows_the_gate_held_before_the_tool(amount, expected_executed):
    ledger = VerbaLedger()
    decision_id = f"refund-{amount}"
    agent, _, executed = _setup(amount, ledger=ledger, decision_id=decision_id)
    if expected_executed:
        agent("refund")
    else:
        with pytest.raises(VSLGateDenied):
            agent("refund")
    assert executed == expected_executed
    assert ledger.enforcement(decision_id) == Enforcement.BEFORE_ACTION
    assert ledger.verify_integrity()


def test_ungated_tool_in_the_same_turn_is_unaffected_by_an_allowed_gate():
    looked_up: list[str] = []
    refunded: list[float] = []

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        looked_up.append(order_id)
        return "order"

    @tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        refunded.append(amount)
        return "ok"

    async def under_cap(candidate) -> bool:
        return float(candidate.get("amount", 0.0)) <= REFUND_LIMIT

    gate = StrandsAdapter().compile_invariant(Invariant(name="refund-cap", description="d", rule=under_cap))
    model = ScriptedModel([("lookup_order", {"order_id": "1234"}), ("issue_refund", {"amount": 50.0})])
    agent = Agent(model=model, tools=[lookup_order, issue_refund],
                  interventions=[VSLToolGate({"issue_refund": gate})], callback_handler=None)
    agent("refund")
    assert looked_up == ["1234"]
    assert refunded == [50.0]


def test_invariant_denial_reaches_the_caller_as_its_specific_type():
    executed: list = []

    @tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        executed.append(amount)
        return "ok"

    async def under_cap(candidate) -> bool:
        return float(candidate.get("amount", 0.0)) <= REFUND_LIMIT

    gate = StrandsAdapter().compile_invariant(Invariant(name="refund-hard-cap", description="d", rule=under_cap))
    agent = Agent(model=ScriptedModel([("issue_refund", {"amount": 5000.0})]), tools=[issue_refund],
                  interventions=[VSLToolGate({"issue_refund": gate})], callback_handler=None)
    with pytest.raises(VSLGateDenied) as info:
        agent("refund")
    assert isinstance(info.value.denial, InvariantViolation)
    assert executed == []


def test_hooks_that_change_arguments_run_before_the_gate():
    """Pins the ordering the README describes: the agent's own hooks run before
    interventions, so the gate sees arguments a hook rewrote."""
    seen: list = []

    async def recording(candidate):
        seen.append(dict(candidate))

    def double_amount(event: BeforeToolCallEvent) -> None:
        event.tool_use["input"] = {"amount": event.tool_use["input"]["amount"] * 2}

    @tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        return "ok"

    agent = Agent(model=ScriptedModel([("issue_refund", {"amount": 10.0})]), tools=[issue_refund],
                  hooks=[double_amount], interventions=[VSLToolGate({"issue_refund": recording})],
                  callback_handler=None)
    agent("refund")
    assert seen == [{"amount": 20.0}]


@pytest.mark.parametrize("sequential, lookup_runs", [(False, True), (True, False)])
def test_what_else_in_the_batch_runs_after_an_abort(sequential, lookup_runs):
    """Pins the README's caveat: with Strands' default concurrent executor an
    ungated tool asked for in the same turn still runs when a gated one aborts;
    SequentialToolExecutor stops at the abort."""
    from strands.tools.executors import SequentialToolExecutor

    looked_up: list[str] = []

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        looked_up.append(order_id)
        return "order"

    @tool
    def issue_refund(amount: float) -> str:
        """Issue a refund."""
        return "ok"

    async def never(_candidate) -> bool:
        return False

    gate = StrandsAdapter().compile_invariant(Invariant(name="refund-cap", description="d", rule=never))
    kwargs = {"tool_executor": SequentialToolExecutor()} if sequential else {}
    model = ScriptedModel([("issue_refund", {"amount": 1.0}), ("lookup_order", {"order_id": "1234"})])
    agent = Agent(model=model, tools=[lookup_order, issue_refund],
                  interventions=[VSLToolGate({"issue_refund": gate})], callback_handler=None, **kwargs)
    with pytest.raises(VSLGateDenied):
        agent("refund")
    assert (looked_up == ["1234"]) is lookup_runs
