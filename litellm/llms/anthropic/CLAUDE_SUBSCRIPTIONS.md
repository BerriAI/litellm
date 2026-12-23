# Claude subscriptions

Keep the model on `anthropic/` and set `anthropic_auth_type: claude_subscription` on its credential to use a Claude subscription OAuth token. Generate a long-lived token with the official `claude setup-token` command. Store that token in the credential’s `api_key` field. Each account needs its own secret reference. A missing credential fails closed even when the host has `CLAUDE_CODE_OAUTH_TOKEN` set. LiteLLM does not refresh these tokens or read or modify Claude Code's credential store

Anthropic controls which subscriptions, clients, and models may use these credentials. Check its [authentication documentation](https://code.claude.com/docs/en/authentication) and [credential-use rules](https://code.claude.com/docs/en/legal-and-compliance). Use only your own credentials in a permitted environment. Do not offer Claude sign-in or proxy subscription access for other users. When all deployments fail, the Router can report that all deployments are in cooldown. This message alone does not establish why a request failed upstream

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

## Connect your own Claude Code login

For single prompts on a private device, an administrator can make a personal connection available in **Your connections**. Configure a name with no API key. Keep this entry out of `model_list`. The proxy only matches the account, and the unmodified Claude Code client runs the prompt directly

```yaml
credential_list:
  - credential_name: personal
    credential_info:
      custom_llm_provider: anthropic
    credential_values:
      anthropic_auth_type: claude_code_per_user
```

Use a LiteLLM login or key that identifies you individually. Sign in to Claude Code on your own device. Check the account and organization before linking them

```bash
claude auth login
claude auth status
lite credentials connect --claude-code personal
printf '%s' 'Reply with exactly the single word pong' | lite claude --user-connection personal
```

The proxy stores an encrypted fingerprint of the email and organization under your authenticated LiteLLM user ID and the credential name. It receives neither the Claude token nor the prompt. The fingerprint detects account changes. It cannot authenticate you to Anthropic. Anyone with access to the same operating system account may already have access to its Claude login. Never run this with a shared home directory or a shared gateway identity

The command checks the binding before and after each prompt. It accepts a result only when the client reports no API key, positive output usage, and no overage. Claude reports overage after inference, so disable paid extra usage in Claude before use if you need a hard limit. There is no gateway inference, failover, or metered retry. Gateway spend logs and guardrails do not cover these direct calls

To change accounts, sign in to Claude Code again and repeat the connect command. **Disconnect** in **Your connections** removes your LiteLLM binding. Run `claude auth logout` separately to sign out of the local client
