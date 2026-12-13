# invoke

The host side of `Host::invoke`: running one attempt against the one deployment router-core picked. Nothing here selects, retries, falls back or records cooldowns.

- `shaping`: the kwargs an attempt sends to its deployment
- `endpoints`: what each public router method does before, around and after the routed call
- `streaming`: stream wrappers, so a stream that fails before its first token fails the attempt
- `slots`: a deployment's `max_parallel_requests`
- `walk`: the retry and fallback metadata stamped on each attempt
- `prompt_management`: prompt-management groups
- `websocket`: admission for each turn of a Responses websocket

A Rust host replaces this with native endpoint calls.

## Proposal for a shared deployment limit

Today, `max_parallel_requests` applies in each worker. With two workers and a limit of one, two calls can reach the same deployment. Adding proxy workers can therefore increase traffic to a backend whose capacity has stayed the same.

The following YAML illustrates a proposed option. LiteLLM does not implement it yet.

```yaml
model_list:
  - model_name: inference
    model_info:
      id: inference-west
    litellm_params:
      model: hosted_vllm/local
      max_parallel_requests: 16
      distributed_max_parallel_requests: 32
general_settings:
  coordination_redis:
    host: redis
    port: 6379
```

Each worker could send up to 16 concurrent attempts, with at most 32 active leases across workers and pods sharing the same Redis namespace and deployment ID. Aliases targeting that ID would share capacity. Require a stable ID, a positive shared limit, and coordination Redis when enabled. Keep existing local limits, including those derived from RPM and TPM, unchanged. Omit the option to avoid any additional Redis calls.

### When a slot belongs to an attempt

For an async call that already takes a deployment slot, check the local limit first. After routing selects a deployment, acquire a shared slot before contacting the provider. Use the existing [Redis parallel request scripts](../../rust/crates/redis-store/src/rate_limits/lua.rs) with a separate deployment key and a unique ID per attempt. Keep API key and team counters independent. If the deployment is full, release the local slot and follow the existing 429 retry and fallback rules. If Redis cannot confirm admission, release the local slot and return 503 without sending the attempt.

Release both slots when the provider call ends. For streams, hold them until upstream completion, failure, or close, including any drain after the client leaves. Release before a retry or fallback and acquire against the next deployment. Removing only the original attempt ID makes a late release harmless.

The existing scripts expire slots based on acquisition time. A long stream can outlive that timeout. Renew an unexpired member and its key atomically using Redis time, without recreating missing members. Stop renewing when the attempt ends so a crashed worker's slot expires. If ownership cannot be confirmed before expiry, cancel the upstream call. A provider may keep generating after cancellation, so the limit bounds leases and cannot guarantee a bound on physical inference jobs during a partition.

### How to verify the proposed behavior

Start two proxy workers using one Redis instance and a shared limit of one. Hold a stream on worker A and send another request to the same deployment on B. Expect 429 and one upstream call. A different deployment should still accept a request. With the option omitted, expect both workers to admit one request each.

Repeat for chat, Responses, and text completions. Keep the first stream open beyond the lease timeout, then close it and confirm B can enter. Repeat with cancellation, a worker crash, a late release from the previous owner, and a fallback to a second deployment. Disconnect Redis before admission and check for 503 and zero upstream calls.
