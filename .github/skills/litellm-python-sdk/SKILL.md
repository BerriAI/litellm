---
name: litellm-python-sdk
description: Call 100+ LLM providers from Python with litellm.completion, acompletion, Router load balancing and fallbacks, structured outputs, tool calling, and cost tracking. Use when integrating the LiteLLM Python SDK directly into an application without running a proxy.
---

# LiteLLM Python SDK

Use this skill when calling LLM providers directly from Python using `litellm`, setting up `Router` fallbacks and retries, requesting structured outputs, or calculating per-call cost.

## Install

```bash
pip install litellm
# or with uv
uv add litellm
```

## Basic Sync and Async Calls

Set the target provider's environment variable (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, etc.) and pass `<provider>/<model>`:

```python
import asyncio
from litellm import acompletion, completion, completion_cost

response = completion(
    model="openai/gpt-5.6",
    messages=[{"role": "user", "content": "Summarize why retries need jitter."}],
)
print(response.choices[0].message.content)
print("Cost (USD):", completion_cost(completion_response=response))

async def stream_example() -> None:
    stream = await acompletion(
        model="anthropic/claude-sonnet-5-6",
        messages=[{"role": "user", "content": "Count from 1 to 3."}],
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)

asyncio.run(stream_example())
```

## Production Routing, Retries, and Fallbacks (`Router`)

For multi-deployment load balancing, automatic cooldowns on 429/5xx errors, and cross-provider fallbacks, use `litellm.Router` instead of bare `completion()`:

```python
from litellm import Router

router = Router(
    model_list=[
        {
            "model_name": "chat-default",
            "litellm_params": {
                "model": "openai/gpt-5.6",
                "api_key": "os.environ/OPENAI_API_KEY",
            },
        },
        {
            "model_name": "chat-fallback",
            "litellm_params": {
                "model": "anthropic/claude-sonnet-5-6",
                "api_key": "os.environ/ANTHROPIC_API_KEY",
            },
        },
    ],
    routing_strategy="simple-shuffle",
    num_retries=2,
    fallbacks=[{"chat-default": ["chat-fallback"]}],
)

response = router.completion(
    model="chat-default",
    messages=[{"role": "user", "content": "Return one word: ok"}],
)
```

## Structured Outputs with Pydantic

Pass a Pydantic `BaseModel` subclass via `response_format`:

```python
from pydantic import BaseModel
from litellm import completion

class IssueSummary(BaseModel):
    severity: str
    root_cause: str

resp = completion(
    model="openai/gpt-5.6",
    messages=[{"role": "user", "content": "Classify: DB connection pool exhausted in prod."}],
    response_format=IssueSummary,
)
parsed = IssueSummary.model_validate_json(resp.choices[0].message.content)
```

## Useful Operational Flags

- **`drop_params=True`:** Drops unsupported provider-specific kwargs instead of raising `UnsupportedParamsError` when swapping providers dynamically.
- **Exception mapping:** LiteLLM normalizes provider errors into OpenAI-compatible exception classes (`litellm.RateLimitError`, `litellm.AuthenticationError`, `litellm.ContextWindowExceededError`, `litellm.Timeout`).
- **Observability callbacks:** Register callbacks via `litellm.success_callback` / `litellm.failure_callback` (for example Langfuse, OpenTelemetry, Datadog, or a custom `CustomLogger` subclass).

## References

- Python SDK Quickstart: https://docs.litellm.ai/docs/
- Router and Fallbacks: https://docs.litellm.ai/docs/routing
- Structured Outputs: https://docs.litellm.ai/docs/completion/json_mode
- Exception Mapping: https://docs.litellm.ai/docs/exception_mapping
