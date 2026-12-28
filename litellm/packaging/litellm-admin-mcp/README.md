# LiteLLM Admin MCP

Connect an agent to your LiteLLM gateway to create keys, add model deployments,
manage MCP servers, skills, teams and budgets, and inspect spending.

Use your own LiteLLM virtual key or JWT. For non-admin callers the standalone connector
lists operator-enabled tools and forwards the caller's credential to each management
endpoint. The gateway checks the operation and resource. Seeing a tool in discovery
does not grant access to its data. Non-admin results are returned inline.
Proxy admins can also read their own saved results while their role and route grants remain active.

The connector checks the caller through `/user/info?admin_mcp=true`. Gateway JWT
auto-registration, when configured, applies to that request. Upgrade the gateway
before updating the connector.

## Connect from a local MCP client

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and add this
server to a client that supports local MCP processes:

```json
{
  "mcpServers": {
    "litellm-admin": {
      "command": "uvx",
      "args": [
        "--isolated",
        "--refresh-package",
        "litellm-admin-mcp",
        "--from",
        "git+https://github.com/BerriAI/litellm.git@main#subdirectory=litellm/packaging/litellm-admin-mcp",
        "litellm-admin-mcp"
      ],
      "env": {
        "LITELLM_BASE_URL": "https://your-gateway.example.com"
      }
    }
  }
}
```

When your client starts the connector without a saved sign-in, the connector lists the
admin tools from its own catalog, with short schemas that point the agent at
`describe_admin_tool`, plus a `sign_in` tool, and opens nothing. The first admin tool
call opens your browser on the gateway's sign-in page instead of running. Sign in with
your own LiteLLM account and approve the request. The call then answers that the tool
has not run yet, and your agent calls it again to run it, so this works in clients that do not
reload their tool list. Clients that do reload it after the connector announces the
change get the gateway's own tool list, without `sign_in`. A call that signs in waits
up to 40 seconds for approval and answers within a minute, so clients with a
one-minute tool timeout get its answer. If the browser window did not appear or you
need longer, it returns the sign-in link, which stays usable for five minutes, and
your agent repeats the call after you approve. When your agent runs on another
computer, such as over SSH, open the link in your own browser and approve. The page it
then opens does not load, because it points at the other computer. Give its full
address to your agent, which calls `sign_in` with it as `callback_url` to finish
signing in.

The connector saves the sign-in under `~/.config/litellm-admin-mcp/sign-ins/`
(under `$XDG_CONFIG_HOME` when set), one file per gateway, readable only by you, and
renews it before it expires, so later runs and other sessions do not ask again. To
sign out, run the same command with `logout`, for example
`LITELLM_BASE_URL=https://your-gateway.example.com uvx --from git+https://github.com/BerriAI/litellm.git@main#subdirectory=litellm/packaging/litellm-admin-mcp litellm-admin-mcp logout`.
It revokes the sign-in's refresh token at the gateway, so the sign-in is no longer
renewed, and removes the saved file. The access token the gateway last issued stays
valid until it expires, and `logout` prints that time. When the gateway rejects the
saved access token, the connector renews it once. A sign-in that still fails, or one
for a user the gateway has blocked, deleted, or deactivated, is revoked and removed the
same way, and the next admin tool call opens the browser sign-in again. A signed-in
user who is not a proxy admin keeps their native gateway permissions, as with their
own key. Browser sign-in needs a gateway that publishes `/.well-known/litellm-cli-auth`
(LiteLLM v1.99.0 or later), and proxy admins also need the `/user/info?admin_mcp=true`
check described above (LiteLLM v1.109.0 or later).

To use an existing key instead, add `"LITELLM_API_KEY": "<your-virtual-key-or-jwt>"`
to `env`. The connector then never opens a browser. Use your client's secret storage
if available, and keep its configuration private.

The connector requires Python 3.12 or later; uv can install a compatible Python.

This configuration automatically checks GitHub's `main` branch whenever your
client starts the MCP server. After a change is merged, restart the MCP connection
or your client to load it; no package version bump or manual reinstall is needed.
`--refresh-package` refreshes this connector's cache, and `--isolated` prevents an
older separately installed tool from taking precedence. See uv's
[tool environments](https://docs.astral.sh/uv/concepts/tools/) and
[cache refresh options](https://docs.astral.sh/uv/concepts/cache/).

If you already configured a release such as `@v0.1.0`, replace its `args` with the
example above once. Existing pinned configurations cannot update themselves from
a README change. Startup requires access to GitHub; a running process keeps its
current version until restarted. For a fixed deployment, replace `@main` with a
release tag or full commit SHA and omit `--refresh-package` and its package name.

Try:

- “List my teams and their budgets.”
- “Create a key for Engineering with a $100 monthly budget.”
- “Add a model named support-chat using openai/gpt-4.1 and the gateway credential openai-production.”

Permissions depend on the action and your role. Creating a deployment also requires a database,
`STORE_MODEL_IN_DB=True`, the exact provider/model ID and provider authentication
configured on the gateway. Use stored credential names or gateway environment
references; keep provider secrets out of chat. Adding a gateway model does not
provision provider-side access or test inference.

## What it exposes

The standalone MCP server builds tools from the gateway's `/openapi.json` every time a client lists tools.
It uses `x-litellm-route-category`, not the display tags. New `management` and `scim` JSON routes appear
without editing a second catalog. The gateway checks route and resource permissions on each request.
The [compatibility table](src/litellm_admin_mcp/operations.json) keeps existing client names, special
upload handlers, and specific exceptions such as `PATCH /router/settings`. New routes outside these
categories are not automatically published. Calls between listings cache schemas for up to five minutes.

- Routing: `get_router_settings`, `get_router_fields`, `update_router_settings`, `create_fallback`, `get_fallback` and `delete_fallback`.
- Manage users, organizations, customers, projects, access groups, SCIM, roles, apps and budget groups.
- Inspect gateway health, audit logs and usage. Manage settings, alerts, policies, guardrails, agents, prompts, plugins and tools.
- Manage MCP servers, submit them for approval, review submissions, check
  connections, inspect tools and manage toolsets.
- Upload, import, scan, review, publish and version skills in Skills Hub.
  Inspect downloads and manage scheduled refreshes.
- Models: list, inspect, add, update, block, unblock and delete deployments.
- Keys: create, inspect, update, rotate, block, unblock and delete keys.
- Teams: create and update teams, manage members, model access and permissions.
- Budgets: create, inspect, update and delete budgets.
- Reporting: inspect users, organizations, spending, activity and request logs.
- Team configuration: inspect and manage callbacks and logging settings.

For example, call `create_fallback` with `{"body":{"model":"primary","fallback_models":["backup"],"fallback_type":"general"}}`.
This replaces the ordered chain for one model and type. Verify with `get_fallback` using
`{"path":{"model":"primary"},"query":{"fallback_type":"general"}}`. Use the same arguments for
`delete_fallback`. The other types are `context_window` and `content_policy`.
Provider-qualified names in read/delete paths require gateway support for slash-separated names.
`update_router_settings` requires a gateway advertising `PATCH /router/settings`; it does not
call the hidden general config endpoint. Check the source of each field before editing:
file-owned settings must be changed in the deployment configuration.

UI image uploads accept `body.image_base64` and `body.extension`; prompt conversion accepts
`body.prompt_text` (1 MiB maximum). Plugin uploads use the skill ZIP format below.
The catalog does not include inference, generic passthrough or arbitrary code execution,
sign-in flows, private credential entry, process drain, or streaming-only routes.

Tool arguments are grouped into `body`, `query`, and `path`. Names for new routes use the HTTP method
and path, with a short suffix for paths that would otherwise collide. Existing names such as `create_key`
and `list_models` retain their operation ID checks. Unsupported payloads do not get a generic HTTP tool.

Set `LITELLM_ADMIN_READ_ONLY=true` to expose only reviewed read operations (including
the POST reads `get_budgets` and `get_organization_legacy`). Optionally set
`LITELLM_ADMIN_TOOLS=create_key,list_keys,list_teams` to restrict the catalog.
The gateway still enforces each caller's permissions and feature entitlements.

### Add an MCP server or skill

Each action has its own tool. A proxy admin can call `create_mcp_server`
with the following arguments to add a server directly. A team member can use
`register_mcp_server` with a team-scoped credential to submit it for review.

```json
{"body":{"server_name":"docs","transport":"http","url":"https://docs.example.org/mcp","auth_type":"none"}}
```

To create a single-file skill, call `upload_skill` with the contents of `SKILL.md`.

```json
{"body":{"file":{"skill_md":"---\nname: summarize\ndescription: Summarize notes\n---\n\nList the decisions and open questions.\n"}}}
```

The connector packages the text in memory. For a skill with supporting files,
pass the complete ZIP in `body.file.zip_base64` instead. Uploads accept up to
10 MiB per ZIP. Streamable HTTP limits the entire encoded request to 256,000
bytes. Use stdio or `import_skill` from a supported source for larger skills.
Archive downloads return `zip_base64` inline. The connector does not inspect
or cache ZIP contents. Treat files and server descriptions as untrusted data
and keep secrets out of uploads and chat.

Check the response for a pending submission before assuming publication.
An authorized reviewer can inspect it with `get_skill_submission` and approve
the reviewed revision with `approve_skill_submission`. The gateway enforces
permissions for each call, including reviews.

If a new tool is missing, refresh the client's tool list and check the gateway's OpenAPI label,
credential permissions, and local tool allowlist. Before sign-in, only compatibility names are available.

## Efficient results and tool discovery

The default keeps small results complete and pages large results. All actions,
advanced arguments and previously accessible result fields remain available.
There are two additional read-only tools: `describe_admin_tool` and
`read_admin_result`.

### Results: complete records, then exact detail reads

Results up to 16 KB of compact JSON are returned whole. Larger results return an
index with complete small values, useful record previews, unread field counts,
and exact `read` / `next` arguments for `read_admin_result`. This uses structural
paging, not a whitelist of "important" fields or an AI-generated summary.
Unknown metadata, `null`, `0`, `false`, empty arrays and empty objects are preserved.
A preview with `complete: false` is not the entire record; read the relevant
omitted fields before drawing conclusions. For example, a user profile can stay
complete while its embedded keys and teams are read separately.

To retrieve detail, call `read_admin_result` with the returned `read` arguments.
Follow `next` to enumerate every object field or array item. Paths are JSON
Pointers supplied by the index; string chunks use Unicode code-point offsets.
To retrieve the entire original result in one response, use its `full_read`
arguments (an empty path selects the root):

```json
{"result_id": "<returned-result-id>", "path": "", "view": "full"}
```

These reads use the same saved result, even if gateway data changes. Reading a
write's result never repeats the write. **Do not repeat a create, rotate or delete
operation just to request a different response view.** Newly created/rotated keys
are always delivered inline in the full result and are never cached.

Every administrative tool also accepts `response: {"view": "full"}` to request
an inline result on its initial call. Set `LITELLM_ADMIN_RESPONSE_VIEW=full` to make
that the process default. Neither setting changes the gateway query, its scope,
or the existing secret-redaction rules.

Snapshots are bound to both the caller's credential and current admin identity,
and expire after five minutes. Each read rechecks authorization before releasing
data. The in-memory store admits at most 16 snapshots per credential and 64 MB of
serialized data in total; it never evicts an unexpired result to make room. When
full, or when a result contains recognizable credentials, the original complete
response is returned inline instead. Expired entries are removed on the next
cache access; shutdown clears the store. HTTP deployments with multiple workers
must route subsequent result reads to the same process. A missing/expired result
does not authorize repeating a write.

Collection pages target 16 KB plus index overhead, up to 20 entries by default;
large individual fields remain explicitly retrievable. Administrative calls
stream at most 16 MB from the gateway in either view, replacing the previous
2 MB limit checked after downloading the entire response. Use upstream pagination
or filters for larger queries. Explicit full reads can be large: request pages
if the client has an output limit.

### Tool search: use the client's native discovery

By default, the server publishes ordinary named MCP tools with their complete
input schemas and individual safety annotations. A client such as Codex can use
native tool search/deferred loading with this interface; no custom dispatcher or
second schema lookup is required. The client controls whether definitions enter
model context eagerly or on demand. The size of `tools/list` is not a measurement
of initial model tokens. See OpenAI's [tool search documentation](https://developers.openai.com/api/docs/guides/tools-tool-search).

For a client that loads every schema upfront, an optional fallback is available:

```sh
export LITELLM_ADMIN_SCHEMA_MODE=discovery
```

This keeps all original tool names, descriptions, required argument groups and
safety annotations, while deferring parameter detail. Before an operation, the
agent calls `describe_admin_tool` with its exact name to obtain **every** supported
argument, constraint, default, example and referenced definition, then calls the
original named tool. Execution still validates the complete gateway schema.
This mode intentionally uses permissive argument declarations; it is not native
tool search and adds a schema lookup. Prefer the default `full` schema mode when
the client already supports native tool search. The helper can also page an
unusually large schema with `response: {"view": "compact"}`.

The tool allowlist and read-only policy apply to discovery and direct execution
in both modes. Helpers cannot invoke administrative operations or arbitrary URLs.

### Client compatibility

Official documentation checked on September 23, 2026. The server uses standard
MCP tools over stdio or Streamable HTTP, so clients control native search and
deferred loading. These are documentation-based compatibility conclusions, not
end-to-end tests inside each application.

| Client | Documented discovery behavior | Suggested schema mode |
| --- | --- | --- |
| [Claude Code](https://code.claude.com/docs/en/mcp#scale-with-mcp-tool-search) | MCP tool search is on by default for supported models/providers. Tool names and server instructions load first; full definitions load when needed. | Keep the default `full`. |
| [Cursor](https://cursor.com/blog/dynamic-context-discovery#4-efficiently-loading-only-the-mcp-tools-needed) | Dynamic MCP discovery keeps definitions in files and loads relevant tools on demand. | Keep the default `full`. |
| [VS Code / GitHub Copilot](https://code.visualstudio.com/docs/agents/reference/ai-settings) | Experimental `github.copilot.chat.virtualTools.threshold` groups tools for on-demand activation; its documented default threshold is 128 tools. The default catalog with its helper tools is below that threshold. | Keep `full` with client-side discovery; consider `discovery` if the client eagerly loads the catalog. |
| [OpenCode](https://opencode.ai/docs/mcp-servers/) | Supports local and remote MCP servers. Its MCP, tools and configuration docs do not establish native tool search and explicitly warn about tool context cost. | `full` works as a standard MCP interface; `discovery` is the fallback to reduce eager schema loading. |

Claude Code requires a model/provider supporting `tool_reference` blocks. Its
current docs list Claude 4.5-generation models and later. It normally disables
tool search if **model traffic** uses a non-first-party `ANTHROPIC_BASE_URL`.
`ENABLE_TOOL_SEARCH=true` can override that proxy fallback only if the proxy
supports the required blocks; other provider or organization restrictions may
still apply. Pointing this MCP at a LiteLLM gateway with `LITELLM_BASE_URL` is a
separate setting and does not itself change Claude Code's model provider.

Claude Code recommends concise server instructions explaining the tool categories
and when to search. This server provides those instructions and keeps them below
its documented default 2,048-character truncation limit. Leave `alwaysLoad` unset
for this server if you want Claude Code to defer its tools.

OpenCode uses an `mcp` configuration map with `type: "local"`, a `command` array
and an `environment` object (rather than the `mcpServers` / `env` example above).
For the lightweight fallback, put `LITELLM_ADMIN_SCHEMA_MODE=discovery` in that
server's `environment`. Remote configurations support bearer `headers` and can
set `oauth: false` for this connector's API-key authentication.

Compact results and exact detail reads work independently of native tool search;
neither requires client-specific extensions or removes administrative actions.

## Host an HTTP connector

For remote clients, run the same package with Streamable HTTP:

```sh
export LITELLM_BASE_URL=https://your-gateway.example.com
export LITELLM_MCP_PUBLIC_URL=https://admin-mcp.example.com
uvx --isolated --refresh-package litellm-admin-mcp \
  --from git+https://github.com/BerriAI/litellm.git@main#subdirectory=litellm/packaging/litellm-admin-mcp \
  litellm-admin-mcp --transport streamable-http --port 8080
```

This command loads the latest `main` on each server start. Restart the hosted
process to apply updates; connected clients can keep the same MCP URL.

Put an HTTPS reverse proxy in front of port 8080. The MCP endpoint is `/mcp` and
the process health endpoint is `/healthz`. The public URL configures accepted
Host and Origin values and the address the sign-in metadata gives clients, so set
`LITELLM_MCP_PUBLIC_URL` whenever the connector sits behind a TLS proxy. One
installation connects to one trusted gateway.

Do **not** set `LITELLM_API_KEY` on the hosted server. Every client uses its own
gateway identity. A client added by URL alone signs in through the gateway in the
browser:

```json
{
  "mcpServers": {
    "litellm-admin": {
      "url": "https://admin-mcp.example.com/mcp"
    }
  }
}
```

The connector answers a request without a credential with standard MCP OAuth
metadata that sends the client to the gateway's sign-in page. The client then
holds the user's own gateway credential, the same kind `lite login` stores, which
works on every gateway route that user can reach, model calls included, for the
gateway's `CLI_JWT_EXPIRATION_HOURS` (24 by default), and the client renews it on
its own. The gateway only returns a sign-in to a loopback callback such as
`http://localhost:<port>`, so this works for clients that finish the sign-in on
the user's machine, such as Claude Code. Clients whose sign-in returns anywhere
else, such as Cursor's `cursor://` app link, Claude Desktop and claude.ai custom
connectors, get an error page from the gateway and need the bearer header below
instead. Browser sign-in needs a gateway
that publishes `/.well-known/litellm-cli-auth` (LiteLLM v1.99.0 or later). The
sign-in page opens on `LITELLM_BASE_URL` itself, so set it to the address users
reach the gateway at in their browser, the one the gateway's `PROXY_BASE_URL`
names, never an address only the connector can reach.

A client can instead send a gateway virtual key or JWT as a bearer header:

```json
{
  "mcpServers": {
    "litellm-admin": {
      "url": "https://admin-mcp.example.com/mcp",
      "headers": {"Authorization": "Bearer <your-virtual-key-or-jwt>"}
    }
  }
}
```

Client configuration varies, so use a client that supports Streamable HTTP. The
gateway checks access to the requested resource. No shared admin credential is
stored by the HTTP service.

Docker is also supported:

```sh
docker build -t litellm-admin-mcp .
docker run --rm -p 127.0.0.1:8080:8080 \
  -e LITELLM_BASE_URL=https://your-gateway.example.com \
  -e LITELLM_MCP_PUBLIC_URL=https://admin-mcp.example.com \
  litellm-admin-mcp
```

Docker packages the checked-out source into the image. Pull the desired revision,
rebuild the image and redeploy the container to update it.

## Using it from the LiteLLM Admin Agent

The [LiteLLM Admin Agent](https://github.com/BerriAI/litellm-admin-agent) can use
this server as its tool provider. The connector owns the admin API integration;
the agent owns the conversation, Slack interface and user sign-in. Other MCP
clients can use this connector independently.

The package exports `litellm_admin_mcp.catalog.OPERATIONS` for clients that need
the offline compatibility names. Clients should discover live tool schemas through
MCP, since endpoint availability depends on the gateway release.

## Operational notes

- Tool calls are not retried automatically. After a write timeout, inspect the
  affected gateway object before retrying. The server does not promise exactly-once writes.
- Provider parameters are filtered from model results. Creating a virtual key
  returns the new key to the authorized client; that client must handle it privately.
- Gateway and model-provider retention settings still apply to their traffic.
- `/healthz` checks the process, not gateway compatibility. Verify a read and a
  disposable create/read/delete workflow against your gateway before rollout.
- HTTPS is required for gateways except local loopback development addresses.

## Development

```sh
cd litellm/packaging/litellm-admin-mcp
uv run --extra test --python 3.12 pytest tests
uv run --extra test --python 3.12 python scripts/benchmark_efficiency.py
uv build
docker build -t litellm-admin-mcp:smoke .
python scripts/smoke_container.py
```

Tests use real MCP sessions with instrumented gateway fixtures; they do not call
an LLM or modify a production gateway. See [SECURITY.md](SECURITY.md) for the
credential boundary and the [contribution guide](../../../.github/CONTRIBUTING.md) for repository rules.
Add a labeled management endpoint and test its authorization before exposing it. Only add an explicit
mapping when preserving a public name or handling a special transport. Never add a generic request tool.
The synthetic benchmark verifies exact reconstruction and reports both the first
page and the cost of retrieving every field; optional `tiktoken` installation adds
comparison token counts. It does not measure client startup context or agent
reasoning quality.

## License

MIT. See [LICENSE](LICENSE). The initial tool inventory and authorization behavior
were extracted from Berri AI's LiteLLM Admin Agent.

Embedded gateways can supply an authorization callback when constructing the connector. The gateway authenticates each caller and receives their original bearer credential on each management API call. Scoped callers receive results inline.
