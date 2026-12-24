# A2A to LiteLLM Completion Bridge

Routes A2A protocol requests through `litellm.acompletion`, enabling any LiteLLM-supported provider to be invoked via A2A.

## Flow

```
A2A Request → Transform → litellm.acompletion → Transform → A2A Response
```

## SDK Usage

Use the existing `asend_message` and `asend_message_streaming` functions with `litellm_params`:

```python
from litellm.a2a_protocol import asend_message, asend_message_streaming
from a2a.types import SendMessageRequest, SendStreamingMessageRequest, MessageSendParams
from uuid import uuid4

# Non-streaming
request = SendMessageRequest(
    id=str(uuid4()),
    params=MessageSendParams(
        message={"role": "user", "parts": [{"kind": "text", "text": "Hello!"}], "messageId": uuid4().hex}
    )
)
response = await asend_message(
    request=request,
    api_base="http://localhost:2024",
    litellm_params={"custom_llm_provider": "langgraph", "model": "agent"},
)

# Streaming
stream_request = SendStreamingMessageRequest(
    id=str(uuid4()),
    params=MessageSendParams(
        message={"role": "user", "parts": [{"kind": "text", "text": "Hello!"}], "messageId": uuid4().hex}
    )
)
async for chunk in asend_message_streaming(
    request=stream_request,
    api_base="http://localhost:2024",
    litellm_params={"custom_llm_provider": "langgraph", "model": "agent"},
):
    print(chunk)
```

## Proxy Usage

Configure an agent with `custom_llm_provider` in `litellm_params`:

```yaml
agents:
  - agent_name: my-langgraph-agent
    agent_card_params:
      name: "LangGraph Agent"
      url: "http://localhost:2024"  # Used as api_base
    litellm_params:
      custom_llm_provider: langgraph
      model: agent
```

When an A2A request hits `/a2a/{agent_id}/message/send`, the bridge:

1. Detects `custom_llm_provider` in agent's `litellm_params`
2. Transforms A2A message → OpenAI messages
3. Calls `litellm.acompletion(model="langgraph/agent", api_base="http://localhost:2024")`
4. Transforms response → A2A format

The proxy then normalizes the client-facing response to the agent's pinned `protocolVersion` (`0.3` or `1.0`). No extra provider config is required for completion-bridge agents — pin `protocolVersion` only if your client expects a specific wire format.

## Classes

- `A2ACompletionBridgeTransformation` - Static methods for message format conversion
- `A2ACompletionBridgeHandler` - Static methods for handling requests (streaming/non-streaming)


### Forward a verified caller token to an AgentCore agent

For AgentCore A2A messages signed with IAM, a proxy operator can allow a runtime to receive the end user's bearer token. Set the runtime ARN in the proxy YAML and restart the proxy.

```yaml
general_settings:
  agentcore_caller_token_runtime_arns:
    - arn:aws:bedrock-agentcore:us-west-2:123456789012:runtime/example-AbC123
```

In your existing custom auth function, after verifying the end user's bearer token, attach that token to the current request before returning the authenticated identity.

```python
from pydantic import SecretStr
from litellm.a2a_protocol.providers.bedrock_agentcore.caller_token import set_agentcore_caller_token

set_agentcore_caller_token(request, SecretStr(verified_bearer_token))
```

Supply the token value without its `Bearer ` prefix. On the AWS runtime, allow the header names `X-Amzn-Bedrock-AgentCore-Runtime-Custom-Gateway-Token-0` through `X-Amzn-Bedrock-AgentCore-Runtime-Custom-Gateway-Token-7`. Agent code can join the values in numeric order. Each part holds up to 4,000 characters, with a total maximum of 32,000.

The default allowlist is empty. The proxy sends token parts only on approved IAM-signed agent invocations through the AWS endpoint. Use a runtime you trust to receive the caller's credentials.
