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

## Claude Managed Agents on Amazon Bedrock

Use **Bedrock Claude Managed Agents** in the Agents form when Bedrock manages the
Claude agent and AgentCore hosts its tools. Use **Bedrock AgentCore** for a
runtime serving A2A directly. The managed agent must already exist.

Configure a [named credential](https://docs.litellm.ai/docs/proxy/model_management)
on the gateway. The caller role needs `bedrock:CreateAnthropicSession` on the
session, agent and environment resources plus `bedrock:SendAnthropicSessionEvents`,
`bedrock:GetAnthropicSessionEventsWithResponseStream`,
`bedrock:GetAnthropicSessionEvents` and `bedrock:GetAnthropicSession` on the sessions it uses. See the
[Bedrock IAM guide](https://docs.aws.amazon.com/bedrock/latest/userguide/claude-managed-agents-bedrock-security.html)
for resource scopes. The agent keeps its own execution role. A role that
federates through web identity (`aws_web_identity_token`) works too, and the
gateway limits that session to the five actions above plus `kms:Decrypt` through
Bedrock, which a project encrypted with a customer managed key checks on each
request. Like other Bedrock calls, a role credential takes the AWS settings it
leaves out, such as the web identity token file, STS endpoint or external ID,
from the gateway's environment.

```yaml
credential_list:
  - credential_name: research-bedrock
    credential_info:
      custom_llm_provider: bedrock
    credential_values:
      aws_role_name: os.environ/RESEARCH_ROLE_ARN
      aws_session_name: litellm-research
```

Alternatively, supply temporary AWS `aws_access_key_id`, `aws_secret_access_key`
and `aws_session_token` in the named credential. The gateway signs with those
keys exactly as given, even when its environment sets `AWS_ROLE_NAME` or
`AWS_PROFILE_NAME`, where other Bedrock calls would assume that role or use that
profile. Rotating that key ID starts a new credential scope. Use a named role
for continuity across role refreshes.

Enter the following fields in the form or register them through the API with
an admin key. Use the [Bedrock region and environment](https://docs.aws.amazon.com/bedrock/latest/userguide/claude-managed-agents-bedrock-api-reference.html)
that own the agent. The environment can be an AgentCore runtime ARN, its
endpoint ARN or the project's self-hosted ID. Omit `aws_project_id` to use the
default project. A project ARN must be in the agent's region. Registration checks the configuration locally. Bedrock checks
access on the first message.

```bash
curl "$GATEWAY/v1/agents" -H "Authorization: Bearer $ADMIN_KEY" \
  -H 'Content-Type: application/json' -d '{
    "agent_name": "research",
    "litellm_params": {
      "custom_llm_provider": "bedrock_claude_managed_agents",
      "agent_id": "agent_EXAMPLE",
      "environment_id": "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/research-abcdefghij",
      "aws_region_name": "us-east-1",
      "litellm_credential_name": "research-bedrock"
    }
  }'
```

Grant a virtual key access to the **registration ID** returned by the gateway.
To start a conversation, omit `contextId`. Supply a fresh `messageId` for each
turn. Save the gateway's `contextId` for follow-ups, even when switching between
buffered and streamed replies.

```python
import os
from uuid import uuid4

import httpx

url = os.environ["GATEWAY"] + "/a2a/research"
headers = {"Authorization": "Bearer " + os.environ["AGENT_KEY"]}


def turn(text, context=None):
    message = {"messageId": uuid4().hex, "role": "user", "parts": [{"kind": "text", "text": text}]}
    if context:
        message["contextId"] = context
    method = "message/stream" if context else "message/send"
    return {"jsonrpc": "2.0", "id": uuid4().hex, "method": method, "params": {"message": message}}


with httpx.Client(headers=headers, timeout=310) as client:
    first = client.post(url, json=turn("Remember the word lilac.")).raise_for_status().json()["result"]
    context = first.get("message", first)["contextId"]
    with client.stream("POST", url, json=turn("Which word?", context)) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            print(line)
```

LiteLLM encrypts the Bedrock session ID inside the returned `contextId`.
Use the same stable `LITELLM_SALT_KEY` on all gateway workers. Rotating the
encryption key invalidates existing contexts. LiteLLM does not expire contexts
or store a session mapping. Bedrock controls the session lifetime. Each
context belongs to its registered agent, AWS destination and authenticated
caller, meaning the key, the signed-in user, the team and any delegating agent.
User IDs taken from request headers do not count. Applications sharing a
virtual key share one identity unless custom authentication verifies each user.

Send one turn at a time. Before accepting a follow-up the gateway checks
that the Bedrock session is idle. With coordination Redis configured, workers
share a five-minute turn lock with a 30-second grace period and remember
submitted message IDs for 24 hours. A Redis outage blocks new turns. An
eviction can remove duplicate protection while leaving the context usable.
Without Redis each process remembers up to 10,000 recent message IDs and
coordinates only its own turns. Separate workers or restarts can permit a
duplicate submission. Do not automatically retry an uncertain write.

The gateway streams complete text messages. Bedrock runs the model and hosted
tools. Interactive approvals, client tools, push notifications and task
management are unsupported. Existing gateway controls and per-query pricing
apply at the agent boundary. Internal Bedrock model and tool charges remain on
AWS. Disconnecting the client can leave work running. If the outcome is
unknown, inspect the upstream session before submitting more work. Removing a
registration does not delete the Bedrock session or its history.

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
