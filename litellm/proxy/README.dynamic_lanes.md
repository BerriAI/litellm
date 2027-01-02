# Dynamic lane allocation for chat completions

Use this when several chat model names share one inference server and a caller can occupy all its concurrent requests. A lane represents one in-flight HTTP chat request, including the stream. LiteLLM can lend all free lanes to a single caller. Once other callers queue, it allocates the next available lanes according to their current usage and weights. Running requests keep their lanes.

This is optional. The existing rate limiters still control token and request rates. The router's dynamic queue responds to provider errors. Lane allocation acts before dispatch, even when the provider is healthy.

## One worker without Redis

When all traffic for a backend passes through a single proxy worker, use an in-memory pool.

```yaml
general_settings:
  dynamic_lane_allocation:
    - name: inference-a
      backend: local
      models: [chat, chat-long]
      slots: 4
      group_by: user
```

Each worker would have its own full allowance. Drain before restarting, replacing configuration or changing workers. Include every alias and enforce a hard cap on the inference server as well. Omit weights for equal shares. Named levels and weights work as in the shared example below. Local mode rejects replication and fencing options when enabled.

Local DLA uses authenticated identity transiently to derive a pool-specific keyed digest. It drops caller counts on release and queue history when the backlog clears. It adds no caller logs or external storage. Explicit weight mappings can themselves contain identifying labels. Review existing proxy and provider logging separately.

## Shared workers with Redis

Local is the default when backend is omitted, even when Redis is configured elsewhere. Set `backend: redis` explicitly on each shared pool, including when upgrading from earlier drafts. Local pools require NUM_WORKERS=1 when declared. Separately launched processes and replicas cannot be detected. There is no automatic local fallback on a coordination failure. Redis receives stable pseudonymous caller digests and request timing metadata. Treat these as linkable data, including in snapshots, command logs and replicas. Do not use this mode where policy forbids exporting caller metadata.

For fenced pools using Redis ACLs, isolate script invocation permissions from data commands. A separate selector for EVALSHA covering the pool keys allows the writer key to be passed to scripts. Restrict data commands to read-only access on the writer key and scope writes to lane state keys. Test script loading and renewal with the actual ACL before rollout.

Add the following to the proxy configuration. Point every worker at the same coordination Redis and list every chat alias for the pool. Replace the sample host, aliases, and team IDs. Choose a slot count measured on your backend under realistic prompt and output lengths.

```yaml
general_settings:
  coordination_redis:
    host: redis
    port: 6379
  dynamic_lane_allocation:
    - name: inference-a
      backend: redis
      models: [chat, chat-long]
      slots: 4
      group_by: team
      levels: {standard: 1, priority: 3}
      default_weight: standard
      weights:
        interactive: priority
        batch: standard
        research: 2
      required_replicas: 1
      max_waiting: 64
      max_waiting_per_caller: 32
      wait_seconds: 30
```

Without a matching pool, the request follows the normal proxy path. Pool names and aliases must be unique. The slot and queue limits each accept integers from 1 to 256. The wait limit accepts 1 to 300 seconds. The example shows the default queue and wait limits. A full queue or expired wait returns HTTP 429. Unavailable coordination returns HTTP 503. Clients should back off and add jitter to retries.

The default grouping is `key`. Each authenticated key gets its own share. The weight lookup uses its administrator-assigned key alias. Use `user` or `team` with authenticated user or team IDs to share capacity across several keys. Only use weight labels controlled by a trusted administrator. Missing identities share one default group. The default weight is 1. Define reusable levels with integer weights from 1 to 100. Both the default and each override accept a level name or an integer. Unknown level names fail configuration validation. Request metadata and the OpenAI `user` field do not select weights.

## Ordering

A caller competes while it has work waiting. Subtract running requests belonging to callers with no further demand from the slot budget. Each competing caller's target is the remaining budget multiplied by its weight and divided by the sum of all competing weights. Inactive accounts take no share.

For example, a single busy team can use all four slots. With both interactive and batch backlogged, their targets are three and one. If research joins too, their targets become two, two thirds, and one and a third. When an account stops sending work, others can use its share as soon as occupied slots free up.

Each caller queues in arrival order. The largest missing whole share is filled first. For ties and fractional shares, the caller with less weighted service wins, then the earlier arrival. Each admission counts as one divided by the caller's weight. New competitors start at the minimum current service. A request waiting half its timeout takes precedence to limit starvation. Running requests are never preempted for fairness. Weights do not guarantee token throughput, completion order, or a specific start ratio when request lengths differ.

## Replication and promotion

The example needs a primary with a connected replica. Set `required_replicas` to the number of replica acknowledgements required for a grant or renewal, from 0 to 16. The default, 0, allows single-node operation and accepts the risk of unreplicated grants. A positive value needs a non-cluster Redis connection to one writer and permission to use [WAIT](https://redis.io/docs/latest/commands/wait/). The proxy checks the lease and writes a short-lived marker on the same connection before waiting up to 700 ms for replica offsets. This adds a round trip. Missing acknowledgements prevent dispatch with HTTP 503. Renewals retry until the safety margin before expiry.

Replica acknowledgement reduces the risk of lost writes. It cannot fence a second writer. Only promote a synchronized replica after fencing the old writer. Arrange enough healthy replicas before resuming admissions. If the new writer may lack live grants, stop admissions until previously dispatched work has drained at the backend. Two independent writable primaries can each admit the full pool. Keep an independent concurrency limit at the backend.

## Optional writer fencing

Set `writer_fence: true` on every proxy serving the pool to require a short-lived permit from an independent authority. The default is false. This feature intentionally fails closed. Before enabling it, provision the authority, verify the Redis ACLs, and drain workers with older settings. A permit fences DLA grants, queued polls, and renewals. It does not disable writes to Redis by other applications. Cleanup remains available so completed calls can return their leases.

The permit key is `dla:v1:{H}:writer`, with the literal braces and H replaced by the lowercase SHA-256 hex digest of the UTF-8 pool name. Apply the same Redis namespace as LiteLLM. The value is the current Redis process's `run_id`, a colon, and its `master_replid` from INFO. Only a master with that exact identity and 5,000 through 15,000 milliseconds of permit life remaining can grant work. DLA checks these fields inside the admission script, before any grant. It also rejects a grant whose confirmation took four seconds or more. A copied permit on a promoted replica fails this check. Missing, expired, persistent, or malformed permits result in HTTP 503.

Use one durable authority outside the replicated data plane. Give only that authority write access to the permit key. Proxy credentials need read access to that key, INFO in scripts, and the normal lane data permissions. Use a standalone primary and test the exact Redis release, proxy, and ACL policy. Managed services that restrict INFO in Lua may refuse fenced admissions.

The authority must serialize owner changes, persist the latest possible expiry before publishing, and renew only the designated process and replication lineage. Publish absolute expiry times using SET PXAT. For example, refresh every three seconds with a 15-second deadline. Keep the authority and Redis clocks synchronized. A stopped heartbeat may leave the former writer eligible until the old permit expires. The controller must never activate two writers at once.

On transfer, stop refreshes, reject stale controller generations, fence the old primary, and wait for the last possible permit to expire. Allow at least one full request lease plus clock skew and verify that the backend has drained before authorizing a different writer. Confirm replica synchronization before enabling admissions. A Redis restart or changed replication lineage requires fresh authorization. If the authority loses its state or clock bounds cannot be guaranteed, stop new work and recover manually. The proxy cannot provide consensus or enforce this policy against independent issuers.

## Operations and limits

This applies to the proxy's four chat completion routes, including Azure-style paths, after model alias resolution. It counts requests through response completion. Retries and fallbacks stay charged to the original pool. Keep fallbacks within a pool. Other endpoints, direct backend clients, detached inference after disconnect, and multiple provider calls within one request can exceed the physical capacity. Configure a server-side concurrency limit as well.

Use a dedicated Redis namespace shared only by participating workers, with eviction disabled and scripting enabled. A queued request polls every 50 ms. Budget for about 20 script calls per second per waiter. The queue is bounded and abandoned waiters expire after three seconds without a poll. Live leases renew every 20 seconds and expire after 60 seconds. If renewal cannot be confirmed before expiry, the proxy requests cancellation. Lost writes during primary promotion, partitions, and backends ignoring cancellation can still cause overlapping inference. Use one authoritative writer and drain before changing policy, clearing Redis, or switching primaries.

Before rollout, send concurrent streaming and non-streaming requests through multiple workers. Check the provider's active request gauge, queue wait, HTTP 429 and 503 rates, and Redis latency. Exercise failure and cancellation against an isolated backend. To roll back, drain the pool, remove `dynamic_lane_allocation`, and restart every worker. No database migration is needed.
