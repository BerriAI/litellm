# Claude subscriptions

Keep the model on `anthropic/` and set `anthropic_auth_type: claude_subscription` on its credential to use a Claude subscription OAuth token. Generate a long-lived token with the official `claude setup-token` command. Store that token in the credential’s `api_key` field. Each account needs its own secret reference. A missing credential fails closed even when the host has `CLAUDE_CODE_OAUTH_TOKEN` set. LiteLLM does not refresh these tokens or read or modify Claude Code's credential store

Anthropic controls which subscriptions, clients, and models may use these credentials. Check its [authentication documentation](https://code.claude.com/docs/en/authentication) and [credential-use rules](https://code.claude.com/docs/en/legal-and-compliance). Use only your own credentials in a permitted environment. Do not offer Claude sign-in or proxy subscription access for other users. When all deployments fail, the Router can report that all deployments are in cooldown. This message alone does not establish why a request failed upstream

## Personal connections for Claude Code

A personal route lets each signed-in Claude Code client use its own subscription. LiteLLM stores a separate gateway grant for each user and never saves a Claude OAuth token. The client signs in to Anthropic and handles refresh. See [subscriptions and gateways](https://code.claude.com/docs/en/llm-gateway#subscriptions-and-gateways) and [Anthropic's credential rules](https://code.claude.com/docs/en/legal-and-compliance).

As an administrator, open **Credentials**, add an Anthropic credential, select **Claude Code per user**, and name it `personal`. The corresponding request to `POST /credentials` has this body.

```json
{
  "credential_name": "personal",
  "credential_info": {"custom_llm_provider": "anthropic"},
  "credential_values": {"anthropic_auth_type": "claude_subscription_per_user"}
}
```

The entry identifies a route. Leave out deployment keys, model IDs, upstream addresses, and tokens. The proxy needs a database, an encryption key, and HTTPS.

As an internal user, open **Your connections** and choose **Connect**. The API equivalent is a bodyless `POST /credentials/personal/user_connection` authenticated as yourself. Save the returned `connection_token` in a private secret store. Connecting again rotates the grant. `GET /credentials/user_connections` reports gateway access only. It cannot tell whether the client has signed in to Claude.

Sign in with `claude auth login` and select your personal subscription. Remove provider API key, auth token, company sign-in, and `apiKeyHelper` overrides. In a private shell with your own LiteLLM virtual key and connection token already loaded, run the following.

```bash
export ANTHROPIC_BASE_URL="https://gateway.example.com/anthropic/claude-code/personal"
export ANTHROPIC_CUSTOM_HEADERS="$(printf 'x-litellm-api-key: %s\\nx-litellm-claude-connection-token: %s' "$LITELLM_API_KEY" "$LITELLM_CONNECTION_TOKEN")"
claude -p "Reply with exactly pong"
```

This route only accepts Messages and token counting from clients with subscription OAuth. The proxy checks the authenticated internal user, the user's grant for this name, and the client headers. It forwards the client's authorization and OAuth beta to Anthropic over HTTPS. An admin key, a different user, or a missing, invalid, or revoked grant cannot select another connection. The route has no deployment fallback. Grant checks read the primary database on every request. Treat the gateway as trusted infrastructure and disable raw header capture at ingress.

Choose **Disconnect** or send `DELETE /credentials/personal/user_connection` as yourself to revoke the gateway grant. Run `claude auth logout` separately to sign out of the client.

## Python Router with the local Claude Code client

For your own single-turn text prompts, install the official Claude Code CLI. Point the SDK at the trusted executable using an absolute path. This example uses Claude Code 2.1.305 and separate subscription tokens. The SDK starts a new process for each attempt with tools, skills and session persistence disabled. Each process has an empty working directory and a private configuration directory. The prompt goes to standard input

```python
import os
from pathlib import Path
from litellm import Router
from litellm.llms.claude_subscription import ClaudeCodeSubscriptionClient

client = ClaudeCodeSubscriptionClient(Path.home() / ".local/bin/claude")
router = Router(
    model_list=[
        {
            "model_name": "claude-subscriptions",
            "litellm_params": {
                "model": "anthropic/claude-sonnet-5-5",
                "anthropic_auth_type": "claude_subscription",
                "api_key": os.environ["CLAUDE_SUBSCRIPTION_PRIMARY"],
                "order": 1,
            },
        },
        {
            "model_name": "claude-subscriptions",
            "litellm_params": {
                "model": "anthropic/claude-sonnet-5-5",
                "anthropic_auth_type": "claude_subscription",
                "api_key": os.environ["CLAUDE_SUBSCRIPTION_SECONDARY"],
                "order": 2,
            },
        },
    ],
    num_retries=2,
    allowed_fails=0,
    cooldown_time=60,
    retry_after=0,
)

response = router.completion(
    client=client,
    model="claude-subscriptions",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

For async calls, use `await router.acompletion(..., client=client)`. The Python client accepts one plain user message per call and rejects streaming, tool calls, message history and generation options. Use the [Claude Code gateway](#claude-code-through-the-gateway) for interactive conversations, streaming and tools. A gateway request cannot opt in to local execution

Without the client object, Chat Completions and native Messages use Anthropic HTTP directly. Plain OAuth requests returned HTTP 429 during testing, even when the official client succeeded. Do not depend on direct HTTP for subscription access. A failed HTTP request never launches a local process

The Router uses the same retry order and cooldowns for both paths. The local client reports authentication failures, quota limits and upstream server errors using the status returned by Claude Code. Set the retry count high enough to attempt the accounts you configure. Keep metered deployments and fallbacks out of the group for subscription-only routing

Subscription authentication rejects API keys and ignores `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, and Anthropic endpoint environment overrides. The HTTP route pins the destination to Anthropic’s HTTPS Messages endpoint. The local client supplies only the selected deployment’s token through `CLAUDE_CODE_OAUTH_TOKEN` to the executable you trust.

LiteLLM reports zero marginal cost for subscription tokens by default. Explicit per-request prices take precedence over this estimate. It applies Anthropic token prices when the response headers indicate paid overage or when you enable `price_subscriptions_at_api_rates`. The local CLI does not provide billing headers. A zero estimate cannot confirm your account’s billing status. Disable paid extra usage and usage-credit auto-reload on each Claude account if you require a subscription-only spending policy. LiteLLM does not change your account's billing settings or promise that Anthropic will never revoke or expire a token

## Add Model

1. In **Add Model**, select **Anthropic** and **Claude subscription OAuth**
2. Create a credential, give it a name and enter a secret reference such as `os.environ/CLAUDE_SUBSCRIPTION_PRIMARY` in **Subscription OAuth token**
3. Select the saved credential for the deployment. Repeat for each account in the same model group
4. For ordered failover, set the deployment order and Router settings shown below

The credential determines how LiteLLM authenticates. Existing Anthropic API key and workload identity deployments keep their current behavior

## Claude Code through the gateway

For an actual Claude Code client, forward its client headers and keep the gateway model name equal to the model you select in Claude Code

```yaml
credential_list:
  - credential_name: claude-primary
    credential_info:
      custom_llm_provider: anthropic
    credential_values:
      anthropic_auth_type: claude_subscription
      api_key: os.environ/CLAUDE_SUBSCRIPTION_PRIMARY
  - credential_name: claude-secondary
    credential_info:
      custom_llm_provider: anthropic
    credential_values:
      anthropic_auth_type: claude_subscription
      api_key: os.environ/CLAUDE_SUBSCRIPTION_SECONDARY
model_list:
  - model_name: claude-sonnet-5-5
    litellm_params:
      model: anthropic/claude-sonnet-5-5
      litellm_credential_name: claude-primary
      order: 1
  - model_name: claude-sonnet-5-5
    litellm_params:
      model: anthropic/claude-sonnet-5-5
      litellm_credential_name: claude-secondary
      order: 2
router_settings:
  num_retries: 2
  allowed_fails: 0
  cooldown_time: 60
  retry_after: 0
general_settings:
  master_key: os.environ/LITELLM_MASTER_KEY
  forward_client_headers_to_llm_api: true
```

Start the proxy with that configuration, then start Claude Code against it

```bash
litellm --config config.yaml --host 127.0.0.1 --port 4000
ANTHROPIC_API_KEY= \
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 \
ANTHROPIC_AUTH_TOKEN="$LITELLM_MASTER_KEY" \
claude --model claude-sonnet-5-5
```

The gateway key authenticates Claude Code to LiteLLM. Each deployment's OAuth token authenticates LiteLLM to Anthropic. Only the configured subscription accounts can receive upstream requests

Live validation used the official Claude Code client through the Messages endpoint. The same accounts rejected plain OAuth API probes with HTTP 429 while accepting the actual client. Protocol compatibility does not establish that an arbitrary third-party client is eligible for subscription inference
