# Rust gateway

The binary reads YAML from `LITELLM_CONFIG` and mounts configured MCP servers alongside inference routes. MCP startup requires a resolvable `general_settings.master_key`. Every MCP and REST request uses the gateway's shared authentication middleware

## Run MCP locally

From the repository root, start the Python fixture in one terminal:

```sh
MCP_HOST=127.0.0.1 MCP_PORT=8090 .venv/bin/python tests/integration/_support/mcp_e2e_upstream_server.py
```

Start the gateway in another terminal with the example configuration:

```sh
LITELLM_MASTER_KEY=local-mcp-key \
LITELLM_CONFIG=litellm/rust/crates/gateway/mcp_config.yaml \
HOST=127.0.0.1 PORT=4000 \
cargo run --manifest-path litellm/rust/Cargo.toml -p litellm-gateway
```

Call a tool through REST:

```sh
curl -sS http://127.0.0.1:4000/mcp-rest/tools/call \
  -H 'Authorization: Bearer local-mcp-key' \
  -H 'Content-Type: application/json' \
  -d '{"server_id":"math","name":"add","arguments":{"a":2,"b":3}}'
```

MCP clients can connect to `/mcp` or the scoped `/math/mcp` endpoint with the same admission credential. Tool names on the MCP endpoint carry the configured alias or server-name prefix

## Configuration behavior

`Config::load` resolves nested `include` files once in breadth-first order. Included lists append and other top-level values replace earlier values. Paths resolve relative to the declaring file, with the root config directory as a fallback

`environment_variables` provides scalar overrides to the injected secret source and HTTP settings without changing process globals. Credentials, static headers, URLs, and stdio environment values can reference `os.environ/NAME`. Model providers and MCP share the host's HTTP settings, including TLS certificates and environment proxies. Explicit environment HTTP settings take precedence over `litellm_settings`

Each MCP entry supports HTTP or stdio transport, an optional pinned `server_id`, alias, tool allowlist, timeout in seconds, and positive `max_concurrent_requests`. Omitted or empty tool allowlists allow all upstream tools. HTTP entries accept `static_headers` and static API-key, bearer, basic, authorization, or token credentials. Stdio entries accept `command`, `args`, and `env`. Use explicit secret references in `env` to pass configured credentials to a child process

The gateway initializes upstreams before opening its listener. Startup fails when credentials cannot be resolved or an upstream cannot initialize. Shutdown cancels upstream connections and terminates owned stdio children

The config schema preserves Python sections, but parsing a section does not implement its service. MCP OAuth, database-backed server management, guardrails, spend accounting, local Python tools, and legacy SSE upstream connections remain unimplemented. Unsupported MCP settings and configured guardrail policies fail at startup. Incoming legacy SSE clients remain supported

## Try an embedded Python success logger

The opt-in `python-logger` Cargo feature runs one trusted Python `CustomLogger` in the gateway process for non-streaming `POST /v1/messages` requests. Put the logger next to the gateway config, for example in `my_hooks.py`.

```python
from litellm.integrations.custom_logger import CustomLogger


class AuditLogger(CustomLogger):
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        print(kwargs["litellm_call_id"], response_obj.id, end_time - start_time, flush=True)


audit_logger = AuditLogger()
```

Add the instance to the local YAML config.

```yaml
litellm_settings:
  success_callback: [my_hooks.audit_logger]
```

From the repository root, use a Python environment with LiteLLM and the logger's dependencies installed.

```sh
source .venv/bin/activate
export PYO3_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD:$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
LITELLM_CONFIG=/path/to/config.yaml \
  cargo run --manifest-path litellm/rust/Cargo.toml -p litellm-gateway --features python-logger
```

The gateway loads the instance when it builds the config. Each successful call supplies a `litellm.ModelResponse`, Python datetimes and a `kwargs` dictionary built from the gateway's standard logging payload. This prototype supports loggers that use that payload and the common call fields. Plugins that depend on Python proxy internals or asynchronous handlers need the Python proxy. The gateway dispatches success logging in the background. Callbacks for different requests can overlap. A Python exception is logged and the successful response still reaches the client.
