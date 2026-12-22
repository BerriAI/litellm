# Ownership

- This package owns
  - choosing Rust or Python for each call, and falling back to Python when Rust is unavailable
  - Python public API compatibility at the native boundary
  - projecting Python settings into the values Rust reads
  - the Python bindings handed to the Rust bridge
  - which installed `litellm-runtime` the SDK loads, and the `litellm.rust_bridge._rust` name it loads it under
- It does not own
  - provider execution, which is Rust core
  - CPython runtime mechanics, which is `litellm-host-python`
  - legacy callback sharing and dispatch policy, which is `callbacks-legacy-python`
- `host/` holds the modules Rust imports by name to reach Python-owned state and behavior. Only Rust calls them, and Rust reaches Python nowhere else. `host/AGENTS.md` states that contract

# Routing

- `catalog.py` decides, the detectors describe the request, `dispatch.py` applies the decision
- Shared detectors live in `detectors.py`; route-only detectors live in `<route>/detectors.py`
- The first matching rule wins. A context no rule matches stays on Python
- Every Python-only exclusion for a route (a `targets` or `features` rule) sits above any Rust rule for that route
- A route whose Python side is `NO_PYTHON` resolves to `RUST_REQUIRED` for every context it can produce
  - `tests/test_litellm_rust/test_public_entries.py` marks such a route `python=None`, so dropping a route's Python changes its entries, its rules and that field together
- A detector reads the same inputs the legacy Python path reads, so the catalog and the fallback agree on which requests need Python
  - A route's context, its target as well as its features, reads `NativeCall.resolved`, so an argument counts the same whether it came by position, by keyword or as a signature default
  - A route's sync and async dispatches read different detector maps when the legacy handlers differ, as the sync Responses handler runs the deployment hook itself. Messages reads one map for both, since Rust serves its async-only pre-request hooks, web search short-circuit and interceptors through host calls
- A detector that raises keeps the call on Python. `PublicDispatch` logs it and never fails the call over routing
- Messages for providers `anthropic`, `anthropic_google_cloud`, `azure_ai`, `bigmodel`, `dashscope`, `databricks`, `deepseek`, `edenai`, `github_copilot`, `minimax`, `opencode_go` and `tencent`, and for the `providers.json` hosts in `REGISTRY_MESSAGES_PROVIDERS`, is `RUST_REQUIRED` and has no Python path
  - their Python request code (`AnthropicMessagesConfig`, `AnthropicGoogleCloudMessagesConfig`, `AzureAnthropicMessagesConfig`, `BigModelMessagesConfig`, `DashScopeAnthropicMessagesConfig`, `DatabricksAnthropicMessagesConfig`, `DeepSeekAnthropicMessagesConfig`, `EdenAIAnthropicMessagesConfig`, `GithubCopilotAnthropicMessagesConfig`, `JSONProviderAnthropicMessagesConfig`, `MinimaxMessagesConfig`, `OpenCodeGoMessagesConfig`, `TencentAnthropicMessagesConfig`) stays as the live reference the parity suite runs the Python leg through, as Vertex and Bedrock keep theirs
  - a call the rules would send to Python (a `MESSAGES_PYTHON_FEATURES` feature or a raising detector) raises `UnsupportedParamsError` from the Python fallback in `litellm/messages/dispatch.py`, which names the detected features
  - `github_copilot` is served by Python for a per-user or GitHub App session (`messages/detectors.py`), which `utils.wrapper_async` attaches and which bypasses the response cache
  - other Messages providers keep the Python fallback
- A Messages call targets `MESSAGES` only when its provider's own Messages config serves it. A deployment with no such config that lists `/v1/messages` in `model_info.supported_endpoints`, like a non-Claude `azure_ai` model, targets `MESSAGES_PASSTHROUGH`, forwarded untranslated to the deployment's own base. Rust serves it for `DEPLOYMENT_PASSTHROUGH_PROVIDERS`, with the flags `_deployment_passthrough` reads from `model_info`, and Python's OpenAI-compatible config serves it for every other provider. An `azure_ai` call bridged to Chat Completions or Responses stays on Python the same way
- `catalog.RULES` is rollout policy with no tests of its own. Tests pass the rules they need, so check these invariants by review whenever `RULES` changes

# Public entries

- Every route serves `a<entry>(...)`, `<entry>(..., a<entry>=True)` and `a<entry>(..., a<entry>=True)` the same way, handing native one identical `NativeCall` with no async flag on the async binding
- `tests/test_litellm_rust/test_public_entries.py` holds this for every route in its table, so a new public route gets a row there

# Execution

- `execution.py` owns generic inline execution, stream iteration and the step classes Rust constructs
- Native entrypoints return an unstarted `Execution`. `execution.synchronous` or `execution.asynchronous` hands it to the caller through `run` or `drive`, so Rust never names a Python driver or stream class
- Keep one driver, implementing generator-style `send` (`send(None)` starts), `throw` and idempotent `close`
- Generic steps and suspension handling never depend on LiteLLM response metadata. Public stream construction, `_hidden_params` and header compatibility stay in the product wrappers, and generic stream heads stay opaque
- Await each selected suspension in the caller's task, so hooks keep their thread, loop and context
- Return a final awaitable as a value instead of awaiting it implicitly
- Closing, cancellation and `GeneratorExit` release the execution without replaying provider work or starting more callbacks

# Fallback

- Native admission may pick Python before execution starts
- A caller or deployment `api_base` the native URL parser reads otherwise than httpx and aiohttp (no host, credentials in the URL, a port Python cannot read, a missing http(s) scheme, whitespace, control or non-ASCII characters) goes to Python's client through `_unsendable_api_base` in `host/routes/messages.py`. The native parser can read a host out of such a base where Python refuses it, sending the operator's key to a host the configuration did not name or mean
- A failure after execution starts is terminal and never triggers fallback
- Creating an unstarted native coroutine acquires no clients or credentials and captures no execution context

# The `LITELLM_RUST` switch

- `decision` treats a blank or invalid `LITELLM_RUST` as unset and caches the parse by raw value. It runs inside SDK calls, so it never fails one over a switch and never validates per call
- It does not put the Rust gateway in front of Python. That is `LITELLM_RUST_FIRST`, which `litellm/proxy/rust_forward/mode.py` reads strictly at startup with this same `RustSwitch` type, stopping the CLI with one line naming the variable

# Native extension

- The extension is built as `litellm_runtime._rust` and ships only in the `litellm-runtime` wheel. The `litellm` and `litellm-core` wheels hold no Rust, and each requires `litellm-runtime` at exactly its own version
- `litellm.rust_bridge._rust` is still the name of the native API. The binary moved to another distribution and the API stayed where it was, on purpose
  - `__init__.py` loads `litellm_runtime._rust` and registers that one module object as `litellm.rust_bridge._rust`, so `from litellm.rust_bridge import _rust`, `from litellm.rust_bridge._rust import X`, and `import litellm.rust_bridge._rust` work as they did before the split
  - Keep both the `import litellm_runtime._rust` statement and the `import_module` call. PyInstaller and other bundlers collect only modules they see in an import statement, and Python 3.15 can defer that statement, so the call does the loading
  - A `#[pyclass]` that names its module names `litellm.rust_bridge._rust`, so a native class keeps the `__module__` it had before the split. Only the module's own `__name__` reads `litellm_runtime._rust`
  - `_rust.pyi` stays in this package and is the stub for that name
  - Name `litellm_runtime` only in `__init__.py`, in packaging, and in the checks that load the extension file out of a wheel. Everything else imports `litellm.rust_bridge._rust`
- `runtime_release.py` is the one place that decides whether an installed runtime loads. `judge` names the four cases and `refusal` turns the two refused ones into the import error
  - The SDK loads only the runtime whose version string equals its own. An older runtime, a newer one, a prerelease, and a local build of the same version are all refused, with the command that installs the right one
  - An SDK with no installed version, such as a source tree on the path, has nothing to compare and loads the installed runtime
  - `__init__.py` asks before it loads the extension, and `import litellm` imports this package, so a missing or refused runtime fails `import litellm` with that error
- Import it with `from litellm.rust_bridge import _rust` and use the attributes `_rust.pyi` declares
- Never add a `None` branch, `getattr` default or stand-in class for a missing extension. A missing runtime is the import error above, never a Python fallback

# Verification

- Check cross-language behavior against a freshly installed extension, covering unstarted-call release, setup ordering, exception identity, sync and async streams, cancellation and GC
- Keep `_rust.pyi` accurate about which APIs return a Future and which return a coroutine
- `_rust.pyi` is hand-written, so declare what PyO3 builds at runtime, not what reads nicer ([classes](https://pyo3.rs/v0.29.2/class.html), [typing](https://pyo3.rs/v0.29.2/python-typing-hints.html))
  - A fieldless `#[pyclass]` enum is a plain class, never an `enum.Enum`. Stub each variant as `Variant: ClassVar[Cls]`, and match it with value patterns, which pyright cannot check for exhaustiveness
  - An enum with fields exposes each variant as a nested subclass of the enum class, with getters for its fields, `__match_args__`, and a `__new__` that takes the fields in order
  - `eq` without `hash` makes instances unhashable, so stub `__hash__: ClassVar[None]  # type: ignore[assignment]`, the way typeshed does. `make test-rust-extension` runs mypy stubtest over the stub, and it stops at the first mypy error
- Unit tests of this package live in `tests/unit/rust_bridge/`, end-to-end Rust path tests in `tests/test_litellm_rust/`
