## Notes

### Setup
- **Trees:** head a807954a501 ran from a fresh detached worktree `/Users/yucheng/wt-lit11969-audit7` and base e5256ac4abb from a fresh detached worktree `/Users/yucheng/wt-lit11969-audit7-base`. Neither had a `.venv`, `.venv-typecheck`, `litellm/rust/target` or a built `_rust.abi3.so`. Both were synced to the VM with `cvm run` (with `UV_PYTHON=3.12` and a per-tree absolute `CARGO_TARGET_DIR` in the env file), and each VM venv was built on Python 3.12. Before any leg, the VM checked the product files against the Mac trees' sha1s. Head's `otel/plumbing/context.py` now hashes the same as base's (59e0f0ef), which confirms the revert. Neither tree was patched.
- **Why a fresh base:** this round adds cells the round-4 base never ran: a caller `tracestate` on every relay and A2A cell, x-pass-`traceparent` cells, the `traceparent` + `tracestate` routes, the `tracestate`-only routes, and the burst's trace routes. The fresh base ran on the VM beside the head.
- **Run:** every leg ran on the VM. Base legs (port 16400) and head legs (port 16401) ran side by side against one shared stack: Postgres 16, Jaeger 1.62 behind a forwarding recorder, self-hosted Langfuse 3 behind an ingest gate, a Mixpanel OTLP sink, a header recorder on 16417 and a real MCP server on 16416. Each leg is a 2-worker proxy with `LITELLM_OTEL_V2=true` and `callbacks: [otel, langfuse_otel, mixpanel]`, using a virtual key in a real team. All containers are named `lit11969-audit7-*`.
- **Secrets:** only `LITELLM_LICENSE` went to the VM, through `--env-file`. No cell calls an LLM, so the model's `OPENAI_API_KEY` and the `/anthropic` credential are placeholders. The master key, Postgres and Langfuse passwords and the per-leg virtual keys lived in `/dev/shm` on the VM and were deleted at teardown.
- **Flag values:**
  - `unset`: env var absent.
  - `false` / `true`: env var `OTEL_IGNORE_CONTEXT_PROPAGATION`.
  - `cfgtrue`: env var absent, `OTEL_IGNORE_CONTEXT_PROPAGATION: "true"` only in config.yaml `environment_variables`.
- **Cells per leg (43, plus the burst):**
  - The 36 round-4 cells: 25 relay, 3 route-`traceparent`, 4 MCP, 4 A2A. The 3 route-`traceparent` cells are now scored.
  - 2 routes whose configured `traceparent` and `tracestate` both equal the caller's (`forward_headers: true` and plain).
  - 2 routes that configure only `tracestate` (`forward_headers: true` and plain; the caller sends its own `traceparent` and `tracestate`).
  - 3 x-pass-`traceparent` cells. The x-pass value equals the caller's `traceparent` on `forward_headers: true` and on a plain relay; or it comes from another trace and adds `x-pass-tracestate`.
  - Every relay and A2A cell now also sends a fresh caller `tracestate` (`aud7c=caller-ts-<hex>`). A route cell whose configured value equals the caller's sends the route's value instead.
  - A burst of 140 concurrent relay requests:
    - 30 on `/relay/routebag-same` and 30 on `/relay/routebag-plain`, each with a caller baggage identical to the route's.
    - 15 each on four burst-only copies of the trace routes (`burst-routetp-same`, `burst-routetp-same-plain`, `burst-routetpts-same`, `burst-routetpts-same-plain`), each with a caller `traceparent` (and `tracestate`) identical to the route's. They get their own configured values, so their traces do not merge with the single cells'.
    - 20 on `/relay/fwd`, each with its own caller baggage, `traceparent` and `tracestate`.

### Scoring changes this round
- **The three route-`traceparent` cells are scored now, with the flipped expectation.** With the flag on, the upstream must receive the route's configured `traceparent` exactly (`route-configured(exact)`), even when it equals the caller's. A route that also configures `tracestate` must send that exact value, and no caller `tracestate` may ride along.
- **Every other relay and A2A cell with the flag on** must send no `traceparent` from the caller's trace and no caller `tracestate`. The exceptions are explicit choices:
  - `preserve_trace_context` must match base-true.
  - An `x-pass-traceparent` must be sent exactly (with its `x-pass-tracestate`).
- **Copied caller `baggage`:** as in round 4. The two new `forward_headers` x-pass-`traceparent` cells are in the copied-baggage group, because their explicit choice is the `traceparent` only. I first scored them in the explicit-choice group, which made 4 cells fail on a rig mistake. After moving them, they pass.
- **Flag unset or false:** the head must still equal base on every observable, now including `tracestate` and the configured-`traceparent` and x-pass classes.

### What the run shows
- **Flag unset or false:** all 86 head cells equal base, and so do the bursts (140 of 140 return 200 in every mode). Unchanged from base:
  - A route-configured `traceparent` equal to the caller's is replaced by the proxy's span in that same trace (`proxy-span-in-route-trace`), and the caller's `tracestate` goes along.
  - A route `traceparent` from a different trace is sent as configured.
- **Flag on (true and cfgtrue), configured trace context is sent as configured:**
  - `relay-routetp-same` and `relay-routetp-same-plain` send the configured `traceparent` exactly; base-true sent `proxy-span-in-route-trace`. Upstream `tracestate` is empty; base-true sent the caller's.
  - `relay-routetpts-same` and `relay-routetpts-same-plain` send both the configured `traceparent` and `tracestate` exactly.
  - `relay-routetp-diff-plain` sends the configured `traceparent` exactly, as in every mode on both sides.
  - The burst confirms it under load: 60 of 60 trace-route requests per flag-on leg carry the configured `traceparent`, and the 30 on `routetpts` routes also the configured `tracestate`. No caller `tracestate` reaches the upstream.
- **Flag on, copied caller trace context is replaced or dropped:**
  - Every relay that copies caller headers (`forward_headers`, `/anthropic`), the plain relays, `/openai` and all A2A agents send the proxy's own trace with no `tracestate`. base-true sent the caller's trace and `tracestate`.
  - Copied caller `baggage` is still dropped (`relay-fwd`, hostile cells, `/anthropic`, `burst-fwd` × 20).
  - `burst-fwd` and both `routebag` burst groups carry no caller `traceparent` or `tracestate`.
- **Flag on, explicit choices still go:**
  - `x-pass-traceparent` is sent exactly. When it equals the caller's own `traceparent`, base-true instead put the proxy's span inside that trace.
  - `x-pass-tracestate` is sent exactly, and `x-pass-baggage` as before.
  - `preserve_trace_context` keeps the caller's `traceparent`, `tracestate` and `baggage` exactly as on base-true.
  - Route, MCP `static_headers` and A2A `static_headers` baggage is sent as configured, including a value byte-identical to the caller's.
  - MCP and A2A `extra_headers: [baggage]` still forward the caller's `baggage`.
- **`cfgtrue` equals `true`** on every cell and on the burst.
- **Route that configures only `tracestate`** (asked to report; not scored beyond "no caller trace context with the flag on"):
  - Base, every mode, and head with the flag unset or false: the upstream gets the proxy's span in the caller's trace and the caller's own `tracestate`. The route's configured `tracestate` never reaches the upstream.
  - Head with the flag on: the proxy's own new trace and no `tracestate` at all. The caller's is dropped, and the configured one is still not sent.
  - This holds on both `forward_headers: true` and a plain relay. It is not a regression: base never sent a `tracestate` configured without a `traceparent`, and W3C ignores a `tracestate` without its `traceparent`.
- **Tracebacks and errors, same on base and head:**
  - 3 tracebacks per leg from the Admin UI static export (a fresh tree has no built UI).
  - 2 `prisma-query-engine ... exited; triggering reconnect` lines per leg, during the proxy shutdown at the end of each leg.
  - The pre-existing `'ascii' codec` 500 on the two non-ASCII baggage cells, on base in every mode and on head with the flag unset or false. With the flag on, head drops the copied value and answers 200, which is scored as intended, as in round 4.

### Rig notes
- The first smoke attempt stopped before starting anything: port 15810 on the VM belongs to another session's `cav5-pg` container. The whole audit7 stack moved to 16400-16417 and 16490 on the VM, which were free. No Mac ports or tunnels were used.
- There was no separate scored smoke leg. The new driver cells were first checked offline on the Mac against the header recorder alone (port 15850, no proxy), and that output was deleted.
- The header and MCP recorder logs were copied into `results-vm/` with credential headers redacted.

### Not covered this round
- Cells outside the change: the chat, Responses, Messages and session cells from rounds 1 to 3, real provider calls, Mixpanel Cloud and Langfuse Cloud (a local sink and a self-hosted Langfuse stood in for them), and WebSocket relays.

### Environment
- The 1Password hook warned on every command (1Password locked). `~/litellm/.env` was used, read only through `grep` into `--env-file` for `LITELLM_LICENSE`.
