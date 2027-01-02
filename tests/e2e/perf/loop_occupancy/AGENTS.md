# Streaming loop occupancy check

What one proxy worker's event loop pays per streamed `/v1/messages` event, compared between two builds. It exists
because LIT-11710 passed every output check: the Rust path cost one bridge round trip per SSE event, the bytes were
identical, and only a busy loop under many long streams showed it

`bench.py` starts `mock_upstream.py` (an Anthropic Messages stream of `MOCK_EVENTS` deltas, `MOCK_GAP_MS` apart,
after `MOCK_FIRST_TOKEN_MS`), then for each round and each leg boots that leg's `litellm` with `--num_workers 1`,
drives `--streams` concurrent closed-loop streams plus a `/health/liveliness` probe every 200 ms from
`stream_client.py`, and reads the worker over the measured window. Legs run interleaved so drift on a shared runner
hits every leg alike

Readings, per leg and round:

- `process_cpu_us_per_event`: CPU of every worker thread per streamed event, from `/proc`, so Linux only. The gate
- `main_cpu_us_per_event`, `loop_busy_cpu`: the loop thread alone. Not gated: the LIT-11710 cost landed mostly on
  Tokio threads and in their GIL turns, so the loop thread moved about 10% while the process moved about 70%
- `lag_mean_ms`, `lag_p99_ms`: how long a callback posted from another thread waits before the loop runs it, from
  `lag_probe/sitecustomize.py`, loaded into the proxy through `PYTHONPATH`. Not gated: rounds of one build differ
  up to 2x at the default load
- `first_byte_p50_s`, `health_p99_s`: what clients saw

The gate is the ratio of head to base medians of `process_cpu_us_per_event`, never a fixed number, so it does not
pin a runner's speed. Rounds of one build agreed within 7% on the runs that set the 1.25 limit. `rust` lists the
`x-litellm-rust` values each leg returned: check it before trusting a comparison, since a leg that silently fell back
to another path measures the wrong thing

CI runs it from `.github/workflows/test-perf-loop-occupancy.yml` only on a PR labelled `perf-tests` or by hand,
never as a required check. Locally, one venv per build (a `litellm` wheel plus the `proxy` extra) and a tools venv
with `httpx`, `psutil`, `pydantic`, `starlette`, and `uvicorn`:

```bash
python tests/e2e/perf/loop_occupancy/bench.py --leg base=/path/base-venv --leg head=/path/head-venv --compare base:head
```

`--leg name=venv,KEY=VALUE` sets env for that leg's proxy, e.g. `LITELLM_RUST_STREAM_PIPE=0`
