# Claude subscriptions

The `claude_subscription/` route authenticates with an existing Claude subscription OAuth token. Generate a long-lived token with the official `claude setup-token` command. Set `CLAUDE_CODE_OAUTH_TOKEN`, or pass a different token as `api_key` on each deployment. LiteLLM does not refresh these tokens or read or modify Claude Code's credential store

Anthropic controls which subscriptions, clients, and models may use these credentials. Check its [authentication documentation](https://code.claude.com/docs/en/authentication) and [credential-use rules](https://code.claude.com/docs/en/legal-and-compliance). A subscription token is not a general-purpose Anthropic API key. Provider authorization and quota errors remain visible to the caller when no configured account can serve the request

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

This route rejects API keys and ignores `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, and Anthropic endpoint environment overrides. It only sends its token to Anthropic's official HTTPS Messages endpoint. Explicitly passed OAuth tokens take precedence over the subscription environment variable. Ordinary `anthropic/` deployments retain their existing authentication and pricing behavior

Included subscription requests have no per-token API cost in LiteLLM. This is marginal token accounting, not an assertion that the subscription itself is free. Disable paid extra usage and usage-credit auto-reload on each Claude account if you require a subscription-only spending policy. LiteLLM does not change your account's billing settings or promise that Anthropic will never revoke or expire a token
