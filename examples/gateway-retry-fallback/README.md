# Inspect gateway retries and fallbacks locally

Run the LiteLLM proxy against a local mock to see a primary deployment fail,
retry once, and fall back to a second model group. A control request runs the
same failure sequence without a configured fallback. Both use synthetic input
and require no provider credentials, database, or telemetry collector.

## Run the proxy and mock

From the repository root, start the mock with Python 3.10 or newer.

```sh
python3 examples/gateway-retry-fallback/mock_provider.py
```

In a second terminal, use a local install of LiteLLM with the proxy extra. To
run from the checkout, run `make install-proxy-dev` and activate `.venv` first.
Both processes listen on loopback. Generate a temporary proxy key for this
session. The mock key is a placeholder for the SDK.

```sh
RETRY_DEMO_PROXY_KEY="sk-$(openssl rand -hex 32)"
LITELLM_MASTER_KEY="$RETRY_DEMO_PROXY_KEY" \
RETRY_DEMO_MOCK_KEY=local-placeholder \
LITELLM_LOCAL_MODEL_COST_MAP=True \
OTEL_EXPORTER=console \
litellm --config examples/gateway-retry-fallback/proxy.yaml --host 127.0.0.1 --port 4000 &
proxy_pid=$!
```

The [proxy config](proxy.yaml) allows one retry and sets a one-second minimum
retry delay. The mock always returns a `429` with `Retry-After: 1` for the
primary deployment and a `200` for the fallback. Cooldowns are disabled for
this recipe so that running the requests again exercises the same routes.

## Compare the requests

Once the proxy reports that startup is complete, run this in the same terminal.
The function sends one non-streaming request, prints its trace ID, and displays
only the status line and retry and fallback counts. Run the probes one at a
time so the mock's timing rows are easy to associate with each request.

```sh
probe() {
  ids=$(python3 -c 'from uuid import uuid4; print(f"{uuid4().hex}-{uuid4().hex[:16]}")')
  printf 'model=%s trace_id=%s\n' "$1" "${ids%-*}"
  curl -sS --max-time 15 -o /dev/null -D - \
    -H "Authorization: Bearer $RETRY_DEMO_PROXY_KEY" \
    -H 'Content-Type: application/json' \
    -H "traceparent: 00-$ids-01" \
    --data "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello from the retry demo\"}]}" \
    http://127.0.0.1:4000/v1/chat/completions |
    awk 'tolower($0) ~ /^(http\/|x-litellm-attempted-(retries|fallbacks):)/'
}

probe primary
probe failure-only
```

The primary request should return HTTP `200` with
`x-litellm-attempted-fallbacks: 1`. The mock should show `primary 429`,
`primary 429`, and `fallback 200`, in that order. The successful response
has `x-litellm-attempted-retries: 0` because the serving group, `fallback`,
succeeded on its first attempt. The mock shows the retry in the primary group.

The failure-only request should return HTTP `429`. Its two mock rows should
both be `primary 429`, with no call to the fallback. Use the mock rows to verify
the retry on the error path, where the success response headers may be absent.

## Read the timing

The mock prints the route, status, and start and end timestamps in milliseconds
from a single monotonic clock. Subtract the first row's start from its end to
get the mock's handling time for the initial attempt. Subtract its end from the
second row's start to see the observed retry gap. That gap includes backoff
and time spent in the gateway and local HTTP transport. The fallback row's
end minus its start gives its handling time.

The config enables the built-in `otel` callback and disables message logging.
Find the request in the proxy's console spans using the trace ID printed by
`probe`. Read the start and end times of the `Received Proxy Server Request`
span for gateway request latency. In the primary request's trace, look for
two `litellm_request` errors for `mock-primary` with
`http.response.status_code=429` and one success for `mock-fallback`.
Use the mock timestamps to measure the gap between attempts. The response
counters carry no individual attempt durations or backoff timing.

If you already use a custom logger, its `log_success_fallback_event` and
`log_failure_fallback_event` hooks report fallback outcomes. The failure-only
control has no fallback configured, so it does not exercise the failed-fallback
hook. For custom logs, keep an allowlist such as outcome, status code, and
duration. Leave request bodies, authorization headers, raw exceptions, and
user IDs out of the log.

When you're done, stop the proxy with `kill "$proxy_pid"`, clear the temporary
key with `unset RETRY_DEMO_PROXY_KEY`, and stop the mock with Ctrl+C.
