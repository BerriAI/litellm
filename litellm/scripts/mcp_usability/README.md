# Agent MCP Usability score

This harness measures how well an agent can use MCP tools through the LiteLLM gateway, compared with connecting to
the same MCP servers directly. It follows the evaluation suggested in the agent usability report from the MCP friction
thread, and is meant to be rerun daily and against every PR that changes how the gateway exposes tools.

## What runs

`upstream.py` serves five real streamable-HTTP MCP servers modeled on the report's catalog: Statsig (50 tools, with
`pathParameters`, `queryParameters`, and `body` wrappers), Datadog (20), pganalyze (25), PlanetScale Insights (30,
every name repeating `planetscale_`), and Resolve (28). That is the report's 153 tools across five servers. Each
server validates arguments against its own schema and returns a detailed error when they are wrong.

`run.py` starts those servers and a LiteLLM proxy from the checkout under test (no database, master key auth), then
measures three arms.

The direct arm connects to each upstream server on its own, the way a user configures them one by one in Claude
Code. The litellm arm connects to the gateway's aggregated `/mcp` endpoint, which is the setup the report describes.
The litellm_proxy arm connects to `/mcp/proxy`, where the agent only sees LiteLLM's `search_tools`,
`get_tool_schema`, and `call_tool`, the generic discovery and invocation path the report says Pi ends up on. The
litellm_plus_direct_statsig arm connects to the aggregated endpoint and to Statsig directly, the duplicate route the
report describes, so every Statsig tool shows up twice.

Tool names are what the model actually sees, `mcp__<connection>__<tool>`, cut to 64 characters with LiteLLM's own
`truncate_tool_name`, which is where names like `..._planetscale_list_que_e4f445da` come from.

## What it scores

Each arm gets a score from 0 to 100, and the gap between the two arms is the cost of going through LiteLLM.

| Part | Weight | Measured as |
| --- | --- | --- |
| Task success | 30 | the final answer contains a value only the right tool returns |
| First tool correct | 20 | the first tool the agent calls is the right upstream tool |
| First call schema-valid | 15 | the first call's arguments validate against the upstream schema |
| Efficiency | 10 | tool calls and prompt tokens relative to the direct arm, capped at 1 |
| Tool surface | 25 | names 40%, metadata fidelity 40%, focused endpoint 10%, flat schemas 10% |

The agent parts come from 13 read-only tasks (reading a feature gate, finding a dashboard, inspecting a database
branch, and so on). Prompts name the entity but not the product, the way people ask, so the agent has to pick the
server too. Each task is run with Claude Sonnet and Claude Haiku, in two client profiles. The `eager`
profile loads every tool definition into the prompt. The `tool_search` profile defers them behind Anthropic's
server-side tool search, which is how Claude Code handles large catalogs. The litellm_proxy arm runs
eager only, since it has just three tools, and is compared with the direct eager cell. Searches, both Anthropic's
server-side tool search and LiteLLM's `search_tools` and `get_tool_schema`, count toward tool calls but not as the
first tool, so first tool means the first call that reaches an upstream tool. The arm's score is the mean over the
model and profile cells.

The tool surface part is deterministic and needs no model calls.

- Names score each visible tool name on three things equally: not truncated to a hash, no repeated product name,
  and length (full marks at 32 characters or less, zero at 64).
- Metadata fidelity checks, against the upstream servers, that the gateway keeps every tool, its description, input
  schema, annotations, and output schema, every upstream server's instructions, structured content on a call, and
  the upstream error text on an invalid call.
- Focused endpoint checks that `/mcp/statsig` exposes exactly the Statsig tools.
- Flat schemas is the share of tools whose arguments are not wrapped in `params`, `pathParameters`,
  `queryParameters`, or `body`.

## Running it

```bash
uv run --no-sync python litellm/scripts/mcp_usability/run.py --out /tmp/mcp-usability
```

This needs `ANTHROPIC_API_KEY` and costs a few dollars at the default 3 repetitions. Each run writes the full result,
including every agent run's tool calls, to `result-<timestamp>.json` in `--out` and prints a summary.

To score a PR, check it out in a worktree and point `--litellm-root` at it. The harness itself always runs from
this checkout, so the measurement does not change with the code under test.

```bash
uv run --no-sync python litellm/scripts/mcp_usability/run.py --litellm-root ../litellm-pr-1234
```

`--skip-agent` scores only the tool surface, with no model calls, which is enough to see whether a naming, metadata,
or focused-endpoint change moved the score.

## UI presets

Every run also checks the MCP server presets from `litellm/proxy/mcp_registry.json` that the Admin UI offers when an admin adds a server. A preset counts as working when nothing stops it on the proxy under test. A stdio preset fails while the proxy reports `mcp_stdio_enabled: false` from `/.well-known/litellm-ui-config`, which is the default since stdio servers need `LITELLM_ENABLE_MCP_STDIO=true`. A package preset fails when its npm or PyPI package is unpublished or deprecated, and a URL preset fails when the URL is local, gone, or answers 404, 410, or 5xx. Auth errors such as 401 count as working. The `presets` line shows the share that works, and `broken` in the result JSON names each failing preset. These checks call npm, PyPI, and each preset URL, and `--skip-presets` turns them off.

## Comparing other gateways

`--external NAME=URL[,FOCUSED_URL]` adds an arm for another MCP gateway that serves the same five upstream servers.
`--upstream-port` pins the upstream ports so that gateway can be configured to reach them, and a bearer token for it
can be passed in `NAME_MCP_TOKEN`. The optional second URL is a route that serves only the Statsig server. Gateways
with at most 10 tools are treated like `/mcp/proxy` and run only the eager profile. Executor arms are recognized by
the connection name `executor`, where `search`, `describe`, and `skills` count as discovery and `call` or `execute`
is credited with the first app tool it reaches. Each arm also reports `agent_score`, the score without the surface
part, because a gateway that only exposes discovery tools has no per-tool metadata to compare.

```bash
uv run --no-sync python litellm/scripts/mcp_usability/run.py --upstream-port 18100 \
  --external agentgw=http://127.0.0.1:18200/mcp,http://127.0.0.1:18200/mcp/statsig \
  --external executor=http://127.0.0.1:4312/mcp
```

`baseline.json` holds the summary of the first full run on `main`.
