---
name: litellm-mcp-gateway
description: Configure LiteLLM Proxy as a centralized MCP Gateway for Streamable HTTP, SSE, and stdio MCP servers with per-key and per-team tool permissions, OAuth or header authentication, and coding-agent client wiring. Use when setting up MCP tools behind LiteLLM.
---

# LiteLLM MCP Gateway

Use this skill when registering MCP servers in LiteLLM Proxy, configuring MCP authentication and key/team permissions, or connecting Claude Code, Cursor, Codex, or REST clients to LiteLLM's MCP Gateway.

## Prerequisites and Key Rules

- **Database storage (for UI / API management):** Set `DATABASE_URL` and `STORE_MODEL_IN_DB=True` (or `general_settings.store_model_in_db: true` in `config.yaml`). To store only MCP servers in the database, set `general_settings.supported_db_objects: ["mcp"]`.
- **Server naming (SEP-986):** LiteLLM prefixes tools with the server name. New server names must comply with SEP-986 (alphanumerics and underscores, for example `github_mcp_server`).
- **Transport defaults differ:** `config.yaml` defaults `transport` to `http` (Streamable HTTP), while the Management API defaults to `sse`. Always specify `transport` (`http`, `sse`, or `stdio`) explicitly.
- **`stdio` is disabled by default:** To run `stdio` MCP servers, set `LITELLM_ENABLE_MCP_STDIO=true` in the proxy's **process environment**. Setting it inside `config.yaml` under `environment_variables` or in the database has no effect.

## Configure `mcp_servers` in `config.yaml`

```yaml
litellm_settings:
  mcp_aliases:
    github: github_mcp_server
    deepwiki: deepwiki_mcp

mcp_servers:
  deepwiki_mcp:
    url: "https://mcp.deepwiki.com/mcp"
    transport: "http"
    allow_all_keys: true

  github_mcp_server:
    url: "https://api.githubcopilot.com/mcp/"
    transport: "http"
    auth_type: "bearer_token"
    auth_value: "os.environ/GITHUB_MCP_TOKEN"

  # Requires LITELLM_ENABLE_MCP_STDIO=true in the proxy process environment
  local_docs_mcp:
    transport: "stdio"
    command: "npx"
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/data/docs"]
```

### Supported `auth_type` Values

- `none`: no auth header sent.
- `api_key`: sends `X-API-Key: <auth_value>`.
- `bearer_token`: sends `Authorization: Bearer <auth_value>`.
- `basic`: sends `Authorization: Basic <base64(username:password)>`.
- `authorization`: sends `Authorization: <auth_value>` verbatim.
- `token`: sends `Authorization: token <auth_value>`.
- `oauth2` / `oauth2_token_exchange`: RFC 8414 discovery + PKCE, client credentials, or RFC 8693 OBO.
- AWS SigV4 (via UI/API): signs outgoing requests for AWS Bedrock AgentCore using IAM credentials.

## Access Control (Keys and Teams)

By default, an MCP server is only visible to keys or teams granted access unless `allow_all_keys: true` is set. Scope a virtual key to specific MCP servers when creating or updating it:

```bash
curl -sS -X POST http://localhost:4000/key/generate \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "key_alias": "eng-mcp-key",
    "object_permission": {
      "mcp_servers": ["github_mcp_server", "deepwiki_mcp"]
    }
  }'
```

## Connect Coding Agents and Clients

Point any Streamable HTTP MCP client at `https://<litellm-host>/mcp` (use HTTPS for any remote gateway; `http://127.0.0.1:4000/mcp` is for local loopback dev only) with a LiteLLM virtual key:

- **Claude Code:**
  ```bash
  claude mcp add --transport http litellm https://litellm.example.com/mcp \
    --header "x-litellm-api-key: Bearer $LITELLM_VIRTUAL_KEY"
  ```
- **Cursor (`.cursor/mcp.json`):**
  ```json
  {
    "mcpServers": {
      "litellm": {
        "url": "https://litellm.example.com/mcp",
        "headers": {
          "x-litellm-api-key": "Bearer <VIRTUAL_KEY>"
        }
      }
    }
  }
  ```
- **Direct REST API (no LLM required):** Call `GET /mcp-rest/tools/list` and `POST /mcp-rest/tools/call` with `Authorization: Bearer $LITELLM_VIRTUAL_KEY` to inspect or invoke registered tools directly.

## References

- MCP Gateway Overview: https://docs.litellm.ai/docs/mcp
- MCP Config Reference: https://docs.litellm.ai/docs/mcp_config_reference
- MCP REST API: https://docs.litellm.ai/docs/mcp_rest_api
- MCP Troubleshooting: https://docs.litellm.ai/docs/mcp_troubleshoot
