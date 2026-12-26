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

## Limit concurrent attempts across workers

`max_parallel_requests` limits each worker separately. Set `distributed_max_parallel_requests` to a positive integer to share a second limit across async router attempts to the same deployment. Leave it unset to avoid the Redis operations.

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

Here each worker can use up to 16 slots, and all workers together can hold up to 32. Use the same stable `model_info.id`, limit, and Redis namespace on every worker and pod. The proxy attaches coordination Redis to the router unless the router has its own Redis configuration. An SDK router needs its own Redis connection.

The router checks the local limit first, including any limit derived from RPM or TPM. It reserves one shared slot before each upstream attempt. A full deployment returns 429 and follows normal retry and fallback rules. Missing or unavailable Redis fails admission with 503. Each retry or fallback acquires its own slot. Streams keep the slot through upstream cleanup.

Slots expire after 90 seconds. Active attempts renew every 30 seconds using Redis time. A late release can only remove its own attempt ID. If a worker dies, its slots expire without a release. If Redis loses state or a live attempt cannot renew before expiry, that attempt can continue without a slot. Account for this when sizing the backend.

This applies to async attempts handled by the Python router host's deployment slot path. Synchronous calls, the standalone Rust gateway, and deployments without the setting do not participate. During a rolling upgrade, workers running the old version do not reserve shared slots.
