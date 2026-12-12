- Target invariants, not completion claims. These supersede the crate guidance below where they conflict

## Boundary migration

Keep domain composition here and execution mechanics in `litellm-host-python`. A helper does not belong in the runtime adapter merely because it uses PyO3. LiteLLM argument rules, provider defaults, public responses, public exception policy and cache or secret-manager compatibility remain product responsibilities

The bridge supplies the Python lifecycle binding and public stream construction to the runtime adapter. Preserve the single inline coroutine driver. Removing the host's hardcoded import must not introduce another driver or a separate asyncio task for caller hooks

`src/callable.rs::wrap_failure` owns callable exception policy here. Resolved-Future construction uses `litellm-host-python::ready_future`, passing an already constructed Python value. Keep cache-specific serialization and disabled-cache results here

Implement the migration in separate steps that preserve public API contracts: first defer route resource setup until prepared arguments and preflight are available, then supply the lifecycle binding and separate public stream construction, then relocate the two helpers. Change the host interface and its consumers together in each step. The `rust.rs` rename is optional and comes last

Each step needs focused regression tests in the owning crate and Python integration coverage where the public contract crosses crates. Verify deferred setup and setup failure ordering, caller task and context identity, sync and async streams, exception provenance, cancellation and GC. Use a fresh installed extension to verify Python behavior and update `_rust.pyi` when public signatures change. Do not treat these instructions as evidence that the migration is complete

## Existing bridge invariants

- Keep this crate the product-specific PyO3 consumer of `litellm-host-python`
  - Own registration, input projection, the route host and the caller callables it answers operations with (file readers, token providers), public response/error construction and the per-call composition of machine, route host and callback contract
  - Legacy callback sharing (the caller's args, kwargs and request object, body/header roots, re-aliasing unchanged body keys) lives in `litellm-callbacks-legacy-python` behind `PublicCall` and `LegacyLogging`. The bridge hands the public call over and keeps no copy
  - Value-oriented execution, sync waiting, nested-runtime checks, signal polling and panic containment live in `litellm-host-python`. Rust async work uses `pyo3-async-runtimes`, Serde output uses `Pythonized<T>`
  - Core owns typed Rust state, the route machine, provider preparation/I/O and normalization. The host driver owns terminal events. The legacy adapter in `litellm-callbacks-legacy-python` owns `Logging` dispatch policy
  - Python, Rust SDK and gateway use one lifecycle-bearing core route entrypoint. Provider helpers stay private, never bridge-accessible transport drivers
  - Built-in provider/config/secret/auth/document preparation stays in Rust. Caller-authored callbacks and focused Python-file reads run only at core-selected points
- Target GIL-enabled CPython explicitly with `#[pymodule(gil_used = true)]`. Detach Rust-only work
  - GIL and tokio invariants, each pinned by a test in `host-python` (`runtime.rs`,
    `gil.rs`) so a regression fails there before it deadlocks a proxy:
    - Never hold the GIL while waiting on the runtime. A sync entrypoint releases it with
      `release_gil` around `block_on`, because every task that attaches would otherwise wait
      on the thread that is waiting on them ([pyo3 parallelism](https://pyo3.rs/v0.29.2/parallelism.html))
    - Never `block_on` from a tokio worker. The sync entrypoints refuse with "cannot run from
      a Tokio context" instead of panicking inside the runtime ([tokio `Runtime::block_on`](https://docs.rs/tokio/latest/tokio/runtime/struct.Runtime.html#method.block_on))
    - Inside a future, `Python::attach` only for GIL-cheap work: cloning a `Py<T>`, building
      a small value, reading a settings snapshot. Anything that can block (a secret manager
      read, a callback that does I/O, an import, a network call) goes through
      `litellm_host_python::attach_blocking`, which runs it on the blocking pool so the async
      workers keep polling other calls ([tokio `spawn_blocking`](https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html)).
      `block_in_place` is not an alternative: it needs a multi-thread worker and still steals it
    - `attach_blocking` work runs on a thread the interpreter did not create (pinned by the
      `threading.get_ident()` test). Like any foreign-thread attach it therefore has no running
      asyncio loop and a fresh `contextvars` context: do not hand it a coroutine or anything
      bound to the caller's loop
    - Dropping the await (an asyncio cancel) does not interrupt the Python call. It runs to
      completion and its result is discarded. A panic in it reaches the awaiting task as a panic
    - Add a case to `gil.rs` when a new seam changes any of these. The tests are the spec
  - Free-threading requires separate runtime/concurrency validation. Omitting the attribute does not opt out on PyO3 0.28+
- Preserve public argument binding and Python object provenance
  - Project only consumed fields at reference read points. No eager whole-graph serialization or equality-based alias reconstruction
  - Preserve provider-specific upload/submission/poll observation and encoding boundaries. Signed/build-captured bytes must not be silently reserialized
- Conversion errors and every failure after the call starts are terminal
  - Disabled/unavailable Rust execution may select legacy once. Callback exceptions never authorize fallback or replay
- Use one ordinary inline `async def` driver in `litellm/rust_bridge/execution.py`, with the Rust handle and call driver in `litellm-host-python`
  - Contract: generator-style `send` (`send(None)` starts), `throw`, idempotent `close`. Explicitly tagged `Await`/`Complete` preserve awaitable final values
  - Validate Created/Running/Suspended/Closed protocol states. The machine yields ops, the driver emits one terminal event, the adapter chooses dispatch policy
  - Defer effectful setup/context reads/timestamps until start. Unstarted-handle destruction releases inputs independently of Python `finally`
  - Catch only the selected await's errors. Start/resume errors propagate, `GeneratorExit` closes without further awaits
  - Inline hooks preserve caller task/thread/loop and context writes. `into_future` creates a separate task and cannot satisfy this contract
- Finalize fallible public response/error construction, replacements and metadata before terminal dispatch
- Make ownership safe across suspension, re-entry, cancellation and GC
  - Keep Rust provider state typed in core. Do not shuttle it through opaque Python transport/response classes
  - Prefer one retained `Py<PyBaseException>` via `PyErr::into_value(py)`. Reconstruct transient `PyErr`s, preserving identity, traceback, cause and context
  - Traverse every owned Python edge, including duplicate references. Traversal cannot call Python
  - Take state out and mark Running under a short borrow, release borrows/locks before Python invocation, publish terminal state before finalizer-capable drops
  - Close/GC/deferred release are idempotent and re-entry-safe, including during Rust unwinding. Release only owned references, never clear caller containers or mask the selected error
  - The machine owns its in-flight provider future. `interrupt` drops it synchronously, so provider captures are released before the driver returns and no task outlives the call
- Verify behavior through a fresh, provenance-checked installed extension and positive Rust execution evidence before replacing the custom coroutine
  - Cover admitted provider workflows, binding/read-point/identity behavior, failure continuation, finalization, no replay, deferred gates, re-entry, GC and cancellation termination
  - Measure real conversion/copy costs before optimizing. Preserve input contracts and capture lifetimes with `PyBackedBytes`, and lookup timing when interning names
  - Ship accurate `_rust.pyi` declarations and typing markers. Distinguish Future-returning bindings from coroutine-returning bindings
- References: [ownership](https://pyo3.rs/v0.29.2/types.html), [GC](https://pyo3.rs/v0.29.2/class/protocols.html#garbage-collector-integration), [exception transfer](https://docs.rs/pyo3/0.29.2/pyo3/struct.PyErr.html#method.into_value), [re-entry](https://pyo3.rs/v0.29.2/class/call.html)
  - [GIL policy](https://pyo3.rs/v0.29.2/free-threading.html), [experimental async limits](https://pyo3.rs/v0.29.2/async-await.html), [task conversion](https://docs.rs/pyo3-async-runtimes/0.29.0/pyo3_async_runtimes/fn.into_future_with_locals.html), [Rust cancellation/delivery](https://docs.rs/pyo3-async-runtimes/0.29.0/pyo3_async_runtimes/tokio/fn.future_into_py.html)
  - [performance](https://pyo3.rs/v0.29.2/performance.html), [PyBackedBytes](https://docs.rs/pyo3/0.29.2/pyo3/pybacked/struct.PyBackedBytes.html), [typing](https://pyo3.rs/v0.29.2/python-typing-hints.html)

Rules for `litellm/rust/crates/python-bridge`.

## Responsibility

`python-bridge` is the PyO3 boundary between Python LiteLLM and Rust transforms.
Keep this crate thin. It exposes LiteLLM Rust APIs, assembles domain requests,
maps domain errors to Python exceptions, and delegates generic conversion and
GIL handling to `litellm-host-python`.

## Bridge Shape

- Reach Python only through `litellm/rust_bridge/host/` and the `litellm.rust_bridge.execution` driver. Never import another LiteLLM module or read a `litellm` global. `litellm/rust_bridge/host/AGENTS.md` lists what may be imported directly
- Prefer one stable method per top-level LiteLLM route, for example
  `messages(...)`, calling the matching `litellm-inference-<fmt>` entrypoint.
- Do not add one exported PyO3 function per provider helper unless there is a
  measured reason.
- Provider dispatch belongs in the `litellm-inference-*` route crate (e.g.
  `litellm_inference_messages`), not in this PyO3 crate.
- Python owns rollout state and fallback. Rust should return errors. Python
  decides whether to raise or fall back. For a rust-only provider/route (no
  Python reference), the Python side is a thin dispatch that calls Rust and
  raises when the bridge is unavailable, with no fallback.
  - Declare it by passing `python=NO_PYTHON` (`litellm.rust_bridge.runtime`)
    to `PublicDispatch.run`/`arun` or `runtime.run`/`arun`, never a stand-in
    callable that raises, and give every context of it a `RUST_REQUIRED`
    catalog rule
  - Any other decision, an unprojectable call, or a bypass raises
    `NoPythonImplementationError` before Rust runs, so a misdeclared route
    fails in tests instead of reaching deleted code. When deleting a route's
    Python implementation, switch its dispatch to `NO_PYTHON` in the same change
- Keep the Python interface minimal (well under 100 lines per route): it only
  marshals inputs and calls Rust. Do not add per-route feature flags, and do
  not put provider dispatch in `litellm/main.py`. It lives in a thin dispatch
  class under `litellm/llms/<provider>/<route>/`.

## Data Handling

- Reuse large immutable bundled data and parsed catalogs across calls, including in
  replacement APIs. Share Rust storage and cache repeated Python projections instead
  of reparsing, serializing or copying the full payload on every access
- Cache owned Python objects with `PyOnceLock<Py<T>>`, then bind and clone references
  while attached. Do not use blocking `OnceLock::get_or_init` while attached
  ([PyO3 initialization](https://pyo3.rs/v0.29.2/faq.html),
  [reference ownership](https://pyo3.rs/v0.29.2/types.html))
- Never reuse Python objects across interpreters or interpreter reinitialization.
  Once-only caches are for immutable data. Reloadable/custom data needs versioned
  entries or invalidation, and caller-mutable Python containers must not be shared
- Test unchanged contents and allocation reuse, not just equal values. Keep this
  coverage when replacing a bundled-data accessor with a catalog API
- OCR payloads can contain personal data and large base64 images. Do not log
  payloads or provider responses.
- Avoid copying large payloads more than needed. The current JSON round-trip is
  acceptable for the first scaffold, but future performance work should evaluate
  direct PyO3 conversion before expanding Rust coverage to image-heavy paths.
- Render a Rust error for Python only in its mapping function, with
  `litellm_error::Report`, never `Debug` or a document's contents. An upstream
  body reaches Python intact as the `RustUpstreamError` args for provider error
  mapping. The 256-character cap applies only to HTTP error diagnostics, not
  response bodies. Do not log those args.

## Pricing

- `src/cost/` is the whole pricing bridge. `RustPrices` lowers one row with `billed_prices` when it is built and holds no Python object after that
- `src/cost/query.rs` answers `ModelCostMap.price`, `bound`, `rates` and `adjust` over one call's `CostLookup` of the cost snapshot. Python hands it the raw facts of a call as a document, which deserializes into litellm-cost's `TokenCall`, and litellm-cost does the rest (which names to try, the service tier and residency spellings, the rows and the price). What stays here is Python-shaped: reading the document and Python rows, the discount and margin config as Python's `float()` reads it, and the PyO3 answers
  - A call the core does not price answers `None`, and Python prices it the old way. That covers `NotPorted`, a deferred candidate list and a call no row prices, so main's own error is still the one raised
- `RustTokenUsage` is the core's `TokenUsage` document, billed through `TokenUsage::billed`, the one conversion from counts to meters
  - It asks `BilledPrices::for_prompt` for the prices on every `calculate` and `quote`, because an empty prompt on a tiered row reads the flat prices
- Python hands it quantities, never a `Usage`. Reading the provider's usage into counts stays in `litellm_core_utils/llm_cost_calc/utils.py`, and every rate rule stays in `litellm-cost`
- `RoutePricing` is the Messages route's `Pricing`, over the snapshot taken when the call is set up. Each price it answers reads that snapshot through one call's `CostLookup`, so the rows are the ones the table holds when the call finishes. It hands the route's call to `litellm_inference_messages::price_call`, which reads it into litellm-cost's `TokenCall` and prices it through the same `candidates::priced` as `ModelCostMap.price`, so a finished `/v1/messages` call resolves its candidates, rows and discount and margin exactly as the Python document does. The pricing identity comes from `host/routes/messages.py` `settings`, which reads it where `Logging.response_cost_calculator` reads it
- A row crosses as the mapping Python holds. A value JSON cannot hold, such as a `datetime` in router `model_info`, is skipped with its key
- The call's provider replaces the row's `litellm_provider` before lowering, because the band edge and the Fireworks cache-read default follow the call

## Tests

- `cargo test --workspace` must compile this crate.
- Python tests must cover bridge disabled, bridge enabled, and module-missing
  fallback behavior for every exposed route.

## Spend log writer

- `src/spend_log_writer.rs` is the Python proxy's door to `spend-log-writer` and to the legacy charge format in `spend-log-row`. It converts Python values into those crates' typed inputs (`DailyRequest`, `DailyPricing`, `BalanceTargets`, `DailyCharge`) and their answers back, and holds no column, key, or count rule
- Python prices what only it can (endpoint, savings, guardrail share, customer margin) and passes it in. Everything else about a daily row is derived in `spend-log-row`, so do not add a parameter that lets Python set a derived column
- Input the format has no place for raises `ValueError`: an unknown field, daily table, or balance entity. Never filter it out here
