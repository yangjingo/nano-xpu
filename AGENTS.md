# Nano-XPU Agent engineering entry

Read [RFC-0003 §4.5](docs/rfcs/0003-agent-native-evolution.md) before changing
the Atom Core. Keep first-party production code within 12,000 nonblank
physical lines (including build glue and comments). Keep existing device
and PD acceptance gates.

- Control: deployment planner creates topology; Router routes requests;
  Scheduler owns per-step request and allocator decisions.
- Architecture: PD/EPD describe stages; AFD describes layer-level execution
  and can coexist with PD/EPD.
- Composition: declare versioned contracts and capabilities; resolve startup
  dependencies once. Logic, State and derived Artifact have separate ownership.
  Do not claim live-state reuse or hot updates from an offline plan.
- Vendor: use pinned external libraries, thin first-party wrappers and typed
  contracts. First-party adapters count toward the code budget.
- Run `nano-xpu inspect atoms` (CPU safe), `python .github/ci/code_budget.py`,
  `python -m compileall -q nanoxpu tests`, and
  `python -m pytest -q tests --ignore=tests/integration --strict-markers`.
  Use real device evidence separately; CPU tests are not CUDA/NPU readiness.
- For failure paths preserve resource owners and positive fence requirements.
  An invalid prefill admission stops that candidate; no generic resource
  release on timeout. Do not weaken tests to promote a candidate.

For component changes, keep one focused commit per atom or coupled contract boundary, including tests. See RFC-0003 §4.7 for the current implemented composition. A failed startup must not release a provider while a dependent cannot fence. Do not conflate CPU fake tests with actual device validation.

The current plans cover Host, Scheduler, CUDA worker and injected PD Stage. See RFC-0003 §4.8. Use explicit source declarations, preserve the 12K budget, and never treat a declared plan as a live device snapshot. Only the restricted owner-local pure scheduler policy change may reuse state; it requires an empty healthy scheduler, verified quiescence and independent acceptance. All other changes default to cold restart. Production HTTP/distributed Apply is not available.

- Run `nano-xpu inspect inventory` and keep source ownership declarations current. Stable framework boundaries require restart. Do not claim RSI completion from source classification or CPU fixtures; cite fixed-commit test evidence and preserve device gates.

Unit declarations in nanoxpu/units are literal-only manifests (not imported as code). Use ServiceRef for execution boundaries and EffectScope for reversible registrations. For explicit multi-file Provider changes, relative imports belong to the staged package; framework/native changes remain restart-required. Distribute only trusted Git histories, never modify live checkout or auto-promote a CPU receipt. See RFC-0003 §4.13. The CPU Worker must also pass the real-checkpoint gate in §4.14.
