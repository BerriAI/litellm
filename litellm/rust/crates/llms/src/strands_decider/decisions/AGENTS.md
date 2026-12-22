# rules

- Speaks the System One wire to a plain base, or to an AgentCore runtime when the base is its ARN, at the runtime's `/invocations` with a session id derived from the ARN. Caller headers AgentCore reserves (`Host`, `X-Amz-*`, `X-Amzn-Bedrock-AgentCore-Runtime-*`) are not sent
- A runtime reports its errors inside a 200 as `{"error": {"code", "message"}}`, which fails the call with the status the code stands for
- A runtime call without a key is signed with SigV4 from the deployment's AWS credentials, which only Python signs, so the route declines it

# references

- `litellm/llms/strands_decider/decisions/transformation.py` (`StrandsDeciderDecisionsConfig`)
- https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-invoke-agent.html
