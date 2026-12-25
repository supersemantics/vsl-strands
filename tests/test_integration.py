"""Unit tests for VSLToolGate against a mock BeforeToolCallEvent.

VSLToolGate.before_tool_call() uses only duck-typed access (event.tool_use), so
these run with or without strands installed. tests/test_real_agent.py covers a
real Strands Agent.
"""

from __future__ import annotations

import warnings

import pytest

from vsl_core.constructs import Fallback, Invariant, PreNode
from vsl_core.exceptions import AutomationDeniedException, InvariantViolation
from vsl_core.metrics import GammaEstimate

from vsl_strands import StrandsAdapter, VSLGateDenied, VSLGateError, VSLToolGate, tool_arguments
from vsl_strands.integration import _FAILURE_BASE


class _Event:
    def __init__(self, name: str, arguments=None):
        self.tool_use = {"toolUseId": "t1", "name": name, "input": arguments if arguments is not None else {}}


_adapter = StrandsAdapter(identity_key="refund-agent")


async def _sufficient(_: object) -> GammaEstimate:
    return GammaEstimate(gamma_hat=5.0)


async def _insufficient(_: object) -> GammaEstimate:
    return GammaEstimate(gamma_hat=0.1)


async def _passing(_: object) -> bool:
    return True


async def _failing(_: object) -> bool:
    return False


def _pre_node(monitor) -> PreNode:
    return PreNode(name="test-pre-node", description="test", monitor=monitor, gamma_threshold=1.1)


def _invariant(rule) -> Invariant:
    return Invariant(name="test-invariant", description="test", rule=rule)


def _kind(action) -> str:
    return action.type


async def test_passing_gate_proceeds():
    handler = VSLToolGate({"refund": _adapter.compile_pre_node(_pre_node(_sufficient))})
    assert _kind(await handler.before_tool_call(_Event("refund"))) == "proceed"


async def test_denial_aborts_by_default():
    handler = VSLToolGate({"refund": _adapter.compile_pre_node(_pre_node(_insufficient))})
    with pytest.raises(VSLGateDenied) as info:
        await handler.before_tool_call(_Event("refund"))
    assert isinstance(info.value, _FAILURE_BASE)
    assert isinstance(info.value.__cause__, AutomationDeniedException)
    assert info.value.denial is info.value.original_exception
    assert info.value.denial.identity_key == "refund-agent"
    assert info.value.tool_name == "refund"
    assert "refund" in str(info.value)


async def test_invariant_denial_keeps_its_specific_type():
    handler = VSLToolGate({"refund": _adapter.compile_invariant(_invariant(_failing))})
    with pytest.raises(VSLGateDenied) as info:
        await handler.before_tool_call(_Event("refund"))
    assert isinstance(info.value.denial, InvariantViolation)
    assert info.value.denial.invariant_name == "test-invariant"


async def test_return_to_model_denies_without_raising():
    handler = VSLToolGate({"refund": _adapter.compile_pre_node(_pre_node(_insufficient))}, on_denial="return_to_model")
    action = await handler.before_tool_call(_Event("refund"))
    assert _kind(action) == "deny"
    assert "test-pre-node" in action.reason


async def test_ungated_tools_pass_through_without_running_gates():
    calls: list = []

    async def recording(candidate):
        calls.append(candidate)

    handler = VSLToolGate({"refund": recording})
    assert _kind(await handler.before_tool_call(_Event("lookup_order"))) == "proceed"
    assert calls == []


async def test_gates_run_in_order_and_the_first_denial_wins():
    order: list[str] = []

    def recording(name, inner):
        async def gate(candidate):
            order.append(name)
            await inner(candidate)
        return gate

    cap = recording("cap", _adapter.compile_invariant(_invariant(_failing)))
    budget = recording("budget", _adapter.compile_pre_node(_pre_node(_sufficient)))
    handler = VSLToolGate({"refund": [cap, budget]})
    with pytest.raises(VSLGateDenied):
        await handler.before_tool_call(_Event("refund"))
    assert order == ["cap"]


async def test_accepts_name_gate_pairs_from_a_spec():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    handler = VSLToolGate({"refund": [("refund-cap", gate)]})
    assert _kind(await handler.before_tool_call(_Event("refund", {"amount": 5}))) == "proceed"
    assert seen == [{"amount": 5}]


async def test_gate_sees_tool_arguments_by_default():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    await VSLToolGate({"refund": gate}).before_tool_call(_Event("refund", {"amount": 900.0}))
    assert seen == [{"amount": 900.0}]


async def test_custom_candidate_input_fn():
    seen: list = []

    async def gate(candidate):
        seen.append(candidate)

    handler = VSLToolGate({"refund": gate}, candidate_input_fn=lambda e: e.tool_use["name"])
    await handler.before_tool_call(_Event("refund"))
    assert seen == ["refund"]


async def test_failing_gate_aborts_fail_closed():
    async def broken(_candidate):
        raise RuntimeError("monitor down")

    with pytest.raises(VSLGateError) as info:
        await VSLToolGate({"refund": broken}).before_tool_call(_Event("refund"))
    assert not isinstance(info.value, VSLGateDenied)
    assert isinstance(info.value.__cause__, RuntimeError)


async def test_failing_gate_denies_in_return_to_model_mode():
    async def broken(_candidate):
        raise RuntimeError("monitor down")

    action = await VSLToolGate({"refund": broken}, on_denial="return_to_model").before_tool_call(_Event("refund"))
    assert _kind(action) == "deny"


async def test_failing_candidate_input_fn_is_fail_closed():
    def bad_extract(_event):
        raise KeyError("amount")

    async def gate(_candidate):
        return None

    with pytest.raises(VSLGateError):
        await VSLToolGate({"refund": gate}, candidate_input_fn=bad_extract).before_tool_call(_Event("refund"))


def test_tool_arguments_handles_missing_input():
    class NoInput:
        tool_use = {"name": "refund"}

    class NoToolUse:
        pass

    assert tool_arguments(NoInput()) == {}
    assert tool_arguments(NoToolUse()) == {}
    assert tool_arguments(_Event("refund", {"amount": 1})) == {"amount": 1}


def test_on_error_is_always_throw():
    handler = VSLToolGate({"refund": _adapter.compile_invariant(_invariant(_passing))})
    assert handler.on_error == "throw"
    assert handler.name == "vsl-tool-gate"
    assert handler.gated_tools == frozenset({"refund"})


@pytest.mark.parametrize(
    "kwargs, gates",
    [
        ({"on_denial": "ignore"}, {"refund": _passing}),
        ({}, {}),
        ({}, {"refund": []}),
        ({}, {"refund": ["not-a-gate"]}),
        ({"name": ""}, {"refund": _passing}),
    ],
)
def test_bad_configuration_is_refused(kwargs, gates):
    with pytest.raises((ValueError, TypeError)):
        VSLToolGate(gates, **kwargs)


def test_identity_key_must_be_non_empty():
    with pytest.raises(ValueError):
        StrandsAdapter(identity_key="")


def test_non_default_fallback_warns():
    pre_node = PreNode(name="p", description="d", monitor=_sufficient, fallback=Fallback(max_retries=5))
    with pytest.warns(UserWarning, match="does not consume"):
        _adapter.compile_pre_node(pre_node)


def test_fallback_that_denies_at_once_does_not_warn():
    pre_node = PreNode(name="p", description="d", monitor=_sufficient,
                       fallback=Fallback(on_failure="AUTOMATION_DENIED", max_retries=0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _adapter.compile_pre_node(pre_node)


def test_compiling_default_gates_warns_about_nothing():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _adapter.compile_invariant(_invariant(_passing))
        _adapter.compile_pre_node(_pre_node(_sufficient))


@pytest.mark.parametrize("answer", ["false", "yes", 1, 0, None])
async def test_a_rule_that_does_not_answer_true_or_false_stops_the_tool(answer):
    async def rule(_: object):
        return answer

    handler = VSLToolGate({"refund": _adapter.compile_invariant(_invariant(rule))})
    with pytest.raises(VSLGateError) as info:
        await handler.before_tool_call(_Event("refund"))
    assert isinstance(info.value.__cause__, TypeError)
