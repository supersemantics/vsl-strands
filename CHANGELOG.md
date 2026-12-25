# Changelog

What changed in each release, and why. Newest first.

## 0.1.0 (unreleased): first version

**Added:** `StrandsAdapter`, a vsl-core `VSLAdapter` that passes `run_conformance_suite`, and
`VSLToolGate`, a Strands Intervention handler that runs compiled gates before named tools.

- **vsl-core 0.6.** A rule must return `True` or `False`, checked with vsl-core's own `require_bool`
  (NumPy's booleans count). Anything else, such as the text `"false"` or `None`, is a gate error:
  the tool does not run. Requires `super-semantics-vsl>=0.6,<0.7`.
- **Abort by default.** A Strands `Deny` only hands the model an error and the run returns
  normally, which is fail-open for a governance gate. `on_denial="abort"` raises `VSLGateDenied`,
  a subclass of Strands' `EventLoopException`, which the event loop passes through unwrapped, so
  the caller of `agent(...)`, `invoke_async` or `stream_async` catches it as itself.
  `on_denial="return_to_model"` returns a `Deny` instead.
- **Fail-closed on gate errors.** A gate that raises anything else gives `VSLGateError` (abort) or
  a `Deny` (return to model). `on_error` is fixed at `"throw"`.
- **Several gates per tool**, in order, first denial wins; accepts the `(name, gate)` pairs
  `Specification.compile()` returns, so a vsl-core governance spec drives the gate directly.
- **Fallback warning only when it matters.** Unlike vsl-maf, `compile_pre_node` stays quiet for a
  Fallback that denies at once (`AUTOMATION_DENIED` or `max_retries=0`), which is what the gate
  does; it still warns for one that asks for retries.

Tested against strands-agents 1.70.0 and vsl-core 0.6.0 on Python 3.10 and 3.13. The tests pin
Strands behaviour the README relies on: hooks run before interventions, and with the default
concurrent tool executor an ungated tool in the same turn still runs after an abort
(`SequentialToolExecutor` stops it).
