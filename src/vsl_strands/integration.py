"""VSLToolGate: a Strands Intervention handler that applies compiled VSL gates
before a tool call runs.

vsl-core does not intercept anything on its own: a compiled gate only ever
raises or returns, on demand, when called. VSLToolGate is that call site, made
reusable for Strands' Interventions mechanism (``Agent(interventions=[...])``).
Strands awaits ``before_tool_call()`` immediately before the tool would run, so
the gate completes strictly before the guarded tool's side effect (F1
pre-commitment).

How a denial reaches your code (strands-agents 1.70)
----------------------------------------------------
A Strands ``Deny`` action (or a hook setting ``event.cancel_tool``) does not stop
the run: the tool does not run, but the model is handed an error tool result
("DENIED: ..."), may retry or carry on, and the agent call returns normally. For
an enforcement layer that is fail-open at the level of the run.

So by default (``on_denial="abort"``) a denial raises ``VSLGateDenied``. It
subclasses Strands' ``EventLoopException``, which the event loop lets bubble up
unwrapped, so it reaches the caller of ``agent(...)`` / ``agent.invoke_async``
as itself, carrying the gate's ``AutomationDeniedException`` (or the more
specific ``InvariantViolation``) as ``.denial`` and as ``__cause__``:

    try:
        result = agent("Refund 900 to order 1234")
    except VSLGateDenied as denied:
        print(denied.denial.reason)

``on_denial="return_to_model"`` returns a Strands ``Deny`` instead: the model is
told the call was denied and the run continues. The tool still never runs. Use
it only when you want the model to explain or try another route, and remember
that your code is then not told about the denial.

If a gate itself fails (a monitor that raises something other than a denial),
VSLToolGate fails closed in both modes: ``"abort"`` raises ``VSLGateError``
chained to the error, ``"return_to_model"`` denies the call. The tool never runs
unguarded. ``on_error`` is fixed at ``"throw"`` so Strands never turns a gate
failure into ``Proceed``.

Strands semantics used here:
  - event.tool_use["name"]   -- the tool being called
  - event.tool_use["input"]  -- the arguments, a dict
  - Interventions run in registration order, after the agent's own hooks; a
    Deny short-circuits later handlers.

Ordering: register VSLToolGate after any intervention that returns
``Transform`` on tool calls, so the gate sees the arguments the tool will get.

`strands` must be importable at runtime for registration on an Agent. The module
still imports without it, so the gate logic can be unit tested alone.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Union

from vsl_core.conformance.protocol import CompiledGate
from vsl_core.exceptions import AutomationDeniedException

try:
    from strands.interventions.actions import Deny as _Deny
    from strands.interventions.actions import Proceed as _Proceed
    from strands.interventions.handler import InterventionHandler as _InterventionHandler
    from strands.types.exceptions import EventLoopException as _EventLoopException

    _HANDLER_BASE: type = _InterventionHandler
    _FAILURE_BASE: type = _EventLoopException
    _HAVE_STRANDS = True
except ImportError:  # allow tests to import this module without strands
    _HANDLER_BASE = object
    _HAVE_STRANDS = False

    class _FallbackEventLoopException(Exception):
        """Stand-in for strands.types.exceptions.EventLoopException when Strands is absent."""

        def __init__(self, original_exception: Exception, request_state: Any = None) -> None:
            self.original_exception = original_exception
            self.request_state = request_state if request_state is not None else {}
            super().__init__(str(original_exception))

    _FAILURE_BASE = _FallbackEventLoopException

    class _Proceed:  # type: ignore[no-redef]
        type = "proceed"

    class _Deny:  # type: ignore[no-redef]
        type = "deny"

        def __init__(self, reason: str = "") -> None:
            self.reason = reason


OnDenial = Literal["abort", "return_to_model"]
_ON_DENIAL_VALUES = ("abort", "return_to_model")

# A tool's gates: one compiled gate, a list of them, or the (name, gate) pairs
# vsl_core.spec's Specification.compile() returns for a decision point.
GateSpec = Union[CompiledGate, Sequence[Union[CompiledGate, "tuple[str, CompiledGate]"]]]


class VSLGateError(_FAILURE_BASE):  # type: ignore[misc, valid-type]
    """A VSL gate failed (not a denial) and the tool was not run unguarded.

    A Strands ``EventLoopException``, so it reaches the caller of the agent as
    itself. The gate's own error is ``original_exception`` and ``__cause__``.
    ``tool_name`` is the tool that did not run.
    """

    def __init__(self, error: Exception, tool_name: str | None = None) -> None:
        super().__init__(error)
        self.tool_name = tool_name
        self._message = f"VSL gate for '{tool_name}' failed; not running the tool unguarded: {error}"

    def __str__(self) -> str:
        return self._message


class VSLGateDenied(VSLGateError):
    """A VSL gate denied a tool call and the run was aborted, fail-closed.

    ``denial`` is the gate's own ``AutomationDeniedException`` (or the more
    specific ``InvariantViolation``); it is also ``__cause__`` and
    ``original_exception``. ``tool_name`` is the tool that was not run.
    """

    def __init__(self, denial: AutomationDeniedException, tool_name: str | None = None) -> None:
        super().__init__(denial, tool_name)
        self.denial = denial
        tool = f" '{tool_name}'" if tool_name else ""
        self._message = f"VSL gate denied tool call{tool}: {denial}"


def tool_arguments(event: Any) -> dict[str, Any]:
    """The tool call's arguments as a plain dict. The usual ``candidate_input_fn``
    for argument-based gates. A missing or non-dict input gives ``{}``, so a
    monitor reading it fails closed."""
    tool_use = getattr(event, "tool_use", None) or {}
    arguments = tool_use.get("input") if isinstance(tool_use, Mapping) else None
    return dict(arguments) if isinstance(arguments, Mapping) else {}


def _normalise(tool_name: str, gates: GateSpec) -> tuple[CompiledGate, ...]:
    items: Sequence[Any] = [gates] if callable(gates) else gates
    result: list[CompiledGate] = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2 and callable(item[1]):
            item = item[1]
        if not callable(item):
            raise TypeError(f"Gate for tool '{tool_name}' is not callable: {item!r}.")
        result.append(item)
    if not result:
        raise ValueError(f"Tool '{tool_name}' has an empty gate list; leave it out to keep it ungated.")
    return tuple(result)


class VSLToolGate(_HANDLER_BASE):  # type: ignore[misc]
    """Strands Intervention handler that applies VSL gates before tools run.

    ``gates_by_tool_name`` maps a tool name to its gates: one compiled gate, a
    list of them (run in order, the first denial wins), or the (name, gate)
    pairs ``vsl_core.spec``'s ``Specification.compile()`` returns. Tools not in
    the mapping pass through ungated.

    ``candidate_input_fn`` extracts what the gates evaluate from the
    ``BeforeToolCallEvent``; it defaults to ``tool_arguments``.

    On denial the tool never runs. What the caller sees depends on
    ``on_denial`` (see the module docstring).
    """

    def __init__(
        self,
        gates_by_tool_name: Mapping[str, GateSpec],
        *,
        candidate_input_fn: Callable[[Any], Any] | None = None,
        on_denial: OnDenial = "abort",
        name: str = "vsl-tool-gate",
    ) -> None:
        if on_denial not in _ON_DENIAL_VALUES:
            raise ValueError(f"on_denial must be one of {_ON_DENIAL_VALUES}, got {on_denial!r}.")
        if not gates_by_tool_name:
            raise ValueError("gates_by_tool_name is empty: VSLToolGate would gate nothing.")
        if not name:
            raise ValueError("name must be a non-empty string.")
        self._gates = {tool: _normalise(tool, gates) for tool, gates in gates_by_tool_name.items()}
        self._extract = candidate_input_fn or tool_arguments
        self._on_denial = on_denial
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def on_error(self) -> str:
        # Never "proceed": a broken gate must not let the tool run.
        return "throw"

    @property
    def gated_tools(self) -> frozenset[str]:
        return frozenset(self._gates)

    async def before_tool_call(self, event: Any, **kwargs: Any) -> Any:
        """Gate the tool call. Strands awaits this before the tool runs."""
        tool_use = getattr(event, "tool_use", None) or {}
        tool_name = tool_use.get("name") if isinstance(tool_use, Mapping) else None
        gates = self._gates.get(tool_name) if tool_name is not None else None
        if gates is None:
            return _Proceed()

        try:
            candidate = self._extract(event)
            for gate in gates:
                await gate(candidate)
        except AutomationDeniedException as denial:
            if self._on_denial == "abort":
                raise VSLGateDenied(denial, tool_name) from denial
            return _Deny(reason=str(denial.reason) if getattr(denial, "reason", None) else str(denial))
        except _FAILURE_BASE:
            raise
        except Exception as error:
            if self._on_denial == "abort":
                raise VSLGateError(error, tool_name) from error
            return _Deny(reason=f"VSL gate for '{tool_name}' failed; the tool was not run.")

        # Only reached if every gate returned normally (F1 pre-commitment).
        return _Proceed()
