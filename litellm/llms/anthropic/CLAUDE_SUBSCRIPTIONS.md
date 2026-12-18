# Claude subscriptions

The `claude_subscription/` route authenticates with an existing Claude subscription OAuth token. Generate a long-lived token with the official `claude setup-token` command. Set `api_key` explicitly on each deployment using its own secret reference. A missing credential fails closed even when the host has `CLAUDE_CODE_OAUTH_TOKEN` set. LiteLLM does not refresh these tokens or read or modify Claude Code's credential store

Anthropic controls which subscriptions, clients, and models may use these credentials. Check its [authentication documentation](https://code.claude.com/docs/en/authentication) and [credential-use rules](https://code.claude.com/docs/en/legal-and-compliance). Use only your own credentials in a permitted environment. Do not offer Claude sign-in or proxy subscription access for other users. When all deployments fail, the Router can report that all deployments are in cooldown. This message alone does not establish why a request failed upstream

## Router configuration

This example shows how to configure the SDK. During live testing, direct SDK requests returned HTTP 429, including the same request sent directly to Anthropic. Use the [Claude Code example](#claude-code-through-the-gateway) for the client tested successfully

```python
import os
from litellm import Router

router = Router(
    model_list=[
        {
            "model_name": "claude-subscriptions",
            "litellm_params": {
                "model": "claude_subscription/claude-sonnet-5-5",
                "api_key": os.environ["CLAUDE_SUBSCRIPTION_PRIMARY"],
                "order": 1,
            },
        },
        {
            "model_name": "claude-subscriptions",
            "litellm_params": {
                "model": "claude_subscription/claude-sonnet-5-5",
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
    model="claude-subscriptions",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

The same model list can be used in a proxy YAML configuration, with token values such as `os.environ/CLAUDE_SUBSCRIPTION_PRIMARY`. Both OpenAI chat completions and Anthropic Messages requests use the existing Anthropic transformations, including streaming and tool calls. Existing Router retries and cooldowns move requests to the next configured deployment after authentication, quota, or transient upstream failures. Streaming follows the Router's existing replay settings. Set the retry count high enough to attempt the accounts you configure. Never configure a lower-priority API deployment unless you intend to allow API-billed fallback

This route rejects API keys and ignores `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, and Anthropic endpoint environment overrides. It only sends its token to Anthropic's official HTTPS Messages endpoint. Ordinary `anthropic/` deployments retain their existing authentication and pricing behavior

LiteLLM reports zero marginal cost for subscription tokens by default. It applies Anthropic token prices when the response headers indicate paid overage or when you enable `price_subscriptions_at_api_rates`. A zero estimate on a response without billing headers cannot confirm your account’s billing status. Disable paid extra usage and usage-credit auto-reload on each Claude account if you require a subscription-only spending policy. LiteLLM does not change your account's billing settings or promise that Anthropic will never revoke or expire a token

## Add Model

In the Admin UI, select **Claude Subscription** under **Add Model**. Set the model name and enter a secret reference such as `os.environ/CLAUDE_SUBSCRIPTION_PRIMARY` in **Subscription OAuth token**. Repeat with the same model group and another reference. For ordered failover, set the deployment order and Router settings shown below

## Claude Code through the gateway

For an actual Claude Code client, forward its client headers and keep the gateway model name equal to the model you select in Claude Code

```yaml
model_list:
  - model_name: claude-sonnet-5-5
    litellm_params:
      model: claude_subscription/claude-sonnet-5-5
      api_key: os.environ/CLAUDE_SUBSCRIPTION_PRIMARY
      order: 1
  - model_name: claude-sonnet-5-5
    litellm_params:
      model: claude_subscription/claude-sonnet-5-5
      api_key: os.environ/CLAUDE_SUBSCRIPTION_SECONDARY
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
