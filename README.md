# vsl-strands

A [Strands Agents](https://strandsagents.com/) (`strands-agents`) adapter for [vsl-core](https://github.com/supersemantics/VSL-Core): implements `vsl_core.conformance.protocol.VSLAdapter` and provides `VSLToolGate`, a Strands Intervention handler that gates tool calls an `Agent` makes before they fire.

Requires vsl-core 0.6 and strands-agents 1.70 or later.

Is:

- A `VSLAdapter` implementation (`StrandsAdapter`) that passes `vsl_core.conformance.suite.run_conformance_suite` with an empty result.
- `VSLToolGate`, an `InterventionHandler` whose `before_tool_call()` awaits the compiled gates before the tool runs, so each gate completes strictly before the guarded tool's side effect (F1 pre-commitment), and makes a denial abort the run fail-closed.
- A home for vsl-core governance specs: `Specification.compile()` hands a decision point's gates straight to `VSLToolGate`.

Is not:

- A replacement for `vsl-core`: the PreNode/Invariant/Fallback/TerminalState constructs, the ledger and the governance vocabulary all live there. This package only compiles and wires them into Strands.
- Automatic interception. `VSLToolGate` must be passed in `interventions=[...]` when creating an `Agent`.

## Install

```bash
pip install vsl-strands
```

This installs vsl-core (`super-semantics-vsl`, imported as `vsl_core`) and `strands-agents` with it. From a local clone of this repo: `pip install -e ".[dev]"`.

Strands uses Amazon Bedrock by default; any Strands model provider works.

## Usage

```python
from strands import Agent, tool
from strands.tools.executors import SequentialToolExecutor

from vsl_core.constructs import PreNode
from vsl_core.ledger import VerbaLedger
from vsl_core.metrics import ROBUST_GAMMA_DEFAULT_THRESHOLD, GammaEstimate
from vsl_strands import StrandsAdapter, VSLGateDenied, VSLToolGate

REFUND_LIMIT = 500.0
REFUND_GATE = "refund-within-policy"
ledger = VerbaLedger()

@tool
def issue_refund(amount: float) -> str:
    """Issue a refund.

    Args:
        amount: Refund amount in USD.
    """
    return f"Refunded {amount}"

async def refund_headroom(candidate) -> GammaEstimate:
    amount = float(candidate.get("amount", 0.0))
    # A ratio where 1.0 is break-even; 0.0 for a missing amount, so the gate fails closed.
    estimate = GammaEstimate(gamma_hat=REFUND_LIMIT / amount if amount > 0 else 0.0)
    ledger.write_gate_decision(
        identity_key="refund-agent",
        primitive_name=REFUND_GATE,
        estimate=estimate,
        gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
    )
    return estimate

gate = StrandsAdapter(identity_key="refund-agent").compile_pre_node(PreNode(
    name=REFUND_GATE,
    description="Refunds must stay comfortably inside the policy limit.",
    monitor=refund_headroom,
    gamma_threshold=ROBUST_GAMMA_DEFAULT_THRESHOLD,
))

agent = Agent(
    system_prompt="Use issue_refund to process refund requests.",
    tools=[issue_refund],
    interventions=[VSLToolGate({"issue_refund": gate})],
    tool_executor=SequentialToolExecutor(),  # see "What else in the turn runs"
)

try:
    result = agent("Refund 900 to order 1234")
except VSLGateDenied as denied:
    print(f"Refund denied before it ran: {denied.denial.reason}")
```

`compile_invariant` works the same way with an `Invariant`. Its denial carries the more specific `InvariantViolation` as `denied.denial`.

`VSLToolGate` takes a mapping from tool name to gates. Tools not in the mapping pass through ungated. A tool can have one gate or a list of them; they run in list order and the first denial wins:

```python
VSLToolGate({"issue_refund": [cap_gate, budget_gate], "email_customer": recipient_gate})
```

## How a denial reaches your code

A Strands `Deny` (or a hook setting `event.cancel_tool`) does not stop the run. The tool does not run, but the model is handed an error result ("DENIED: ..."), may retry or carry on, and the agent call returns normally, so your code never learns about the denial. For a governance gate that is fail-open at the level of the run. (Checked against strands-agents 1.70.0; `tests/test_real_agent.py` pins it.)

So by default (`on_denial="abort"`) a denial raises `VSLGateDenied`. It subclasses Strands' `EventLoopException`, which the event loop lets through unwrapped, so it reaches the caller of `agent(...)`, `agent.invoke_async(...)` or `agent.stream_async(...)` as itself. `denied.denial` is the gate's `AutomationDeniedException` or `InvariantViolation` (also the exception's `__cause__`), and `denied.tool_name` is the tool that did not run. The model is never called again in that turn, and the agent can be used again afterwards.

`on_denial="return_to_model"` returns a Strands `Deny` instead: the model gets the denial reason as a tool error and the run continues. The tool still never runs. Use it only when you want the model to explain the refusal or take another route, knowing your code is not told.

A gate that fails for another reason (a monitor raising `RuntimeError`, say) raises `VSLGateError` in `"abort"` mode and denies the call in `"return_to_model"` mode, so the tool never runs unguarded. `VSLGateDenied` is a subclass of `VSLGateError`, so `except VSLGateError` catches both. `VSLToolGate.on_error` is always `"throw"`: Strands' fail-open `"proceed"` is never used.

## What else in the turn runs

When the model asks for several tools in one turn, each gated tool's gates still run before that tool. What happens to the other tools in the turn depends on the tool executor:

- Strands' default `ConcurrentToolExecutor` starts them together, so an ungated tool in the same turn still runs when a gated one aborts.
- `SequentialToolExecutor` runs them in order and stops at the abort; tools after it don't run.

Use `SequentialToolExecutor` when a denial should stop everything the model asked for in that turn.

## How it works in Strands

Strands awaits `before_tool_call(event)` on every intervention handler before each tool runs:

- `event.tool_use["name"]`: the tool being called.
- `event.tool_use["input"]`: the arguments, a dict. `tool_arguments(event)` returns a copy, or `{}` if it is missing, and is the default `candidate_input_fn`.
- Interventions run in registration order, after the agent's own hooks (`hooks=[...]`), so a hook that rewrites `tool_use` runs before the gate and the gate sees what the tool will get.

Register `VSLToolGate` after any intervention that returns `Transform` on tool calls, for the same reason.

## Using a governance spec

vsl-core's `vsl-governance.yaml` names decision points and the gates on each. Name a decision point after the tool it guards, and `Specification.compile()` gives you its gates, in the spec's order, ready for `VSLToolGate`:

```python
from vsl_core.spec import build_spec

spec = build_spec("refund-agent.yaml")
gates = spec.compile(StrandsAdapter(identity_key="refund-agent"), "issue_refund",
                     ledger=ledger, decision_id=lambda candidate: current_decision_id)
agent = Agent(tools=[issue_refund], interventions=[VSLToolGate({"issue_refund": gates})])
```

With `ledger=`, vsl-core records every gate decision itself, so the rule and monitor functions stay pure. `tests/test_spec.py` runs vsl-core's own refund example spec through a real agent.

## Writing gate values honestly

vsl-core never measures Gamma: your monitor computes `gamma_hat` and the gate only compares it, passing when it is strictly above `max(threshold, 1 + delta_estimation_error)`.

- Build it as a ratio where 1.0 is break-even: a limit divided by the requested amount, a judge's score divided by its break-even score.
- Return `0.0` when the input is missing or unreadable, so the gate fails closed.
- Never pass a raw 0–1 confidence, or a confidence the model supplies in the tool's own arguments.
- Keep thresholds above 1.0 (`ROBUST_GAMMA_HIGH_STAKES_THRESHOLD`, 1.2, for payments, medical and legal actions). For a rule that must never be broken, use an `Invariant`.

## `VSLToolGate` doesn't consume `Fallback`

A `PreNode`'s `Fallback` is policy data only here: on denial `VSLToolGate` acts once, immediately, with no retry loop. `compile_pre_node` warns (`UserWarning`) when a `Fallback` asks for retries, so this can't be silently assumed. A Fallback that denies at once (`on_failure="AUTOMATION_DENIED"` or `max_retries=0`) is what `VSLToolGate` does anyway, so it compiles without a warning.

## Recording decisions: the ledger doesn't write itself

Nothing in this package writes to a `VerbaLedger`. That is the application's choice, and vsl-core's conformance contract forbids an adapter from making it. Either pass `ledger=` to `Specification.compile()`, or record each gate's decision from inside its monitor or rule with `write_gate_decision()`, as in the usage example above:

- For a PreNode, pass the monitor's `GammaEstimate` and the PreNode's `gamma_threshold`. `allowed` is then computed with the same check the gate makes, and a contradiction is refused.
- For an Invariant, pass `allowed=holds`.
- Pass a `decision_id` to group a decision's records.

A denied gate's record flags drift, so follow it from your `except VSLGateDenied` block with a `PRE_NODE` entry (the block) and, for an Invariant, the `TERMINAL` entry it ends in, as `examples/refund_agent.py` does. `ledger.audit()` then still lists the `VERIFICATION` and human-authorised transition a reviewer owes. An agent with no ledger calls produces working gates and no audit trail, and this package won't warn you.

To show whether each gate held before its tool, also record the tool call with `write_action()`, from the tool's body, under the same `decision_id`. `ledger.enforcement(decision_id)` then returns `BEFORE_ACTION`, `AFTER_ACTION` or `NOT_OBSERVED`, computed from the order of the records:

```python
ledger.write_action(identity_key="refund-agent", action_name="issue_refund", decision_id=decision_id)
```

`VerbaLedger` accepts any `LedgerStore`: `JsonlLedgerStore` for a local append-only file, or the optional immudb store in vsl-core.

## Example

`examples/refund_agent.py` runs a Bedrock-backed refund agent with a hard-cap Invariant and a budget PreNode on `issue_refund`, three requests (allowed, denied, blocked), and prints each decision's enforcement and the ledger's integrity.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no AWS credentials: `tests/test_real_agent.py` and `tests/test_spec.py` drive a real Strands `Agent` with a scripted model.

## License

Apache License 2.0. See [LICENSE](https://github.com/supersemantics/vsl-strands/blob/HEAD/LICENSE).
