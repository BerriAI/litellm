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
      group_by: team
      levels: {standard: 1, priority: 3}
      default_weight: standard
      weights:
        interactive: priority
        batch: standard
        research: 2
      max_waiting: 64
      max_waiting_per_caller: 32
      wait_seconds: 30
```

Each worker would have its own full allowance. Drain before restarting, replacing configuration or changing workers. Include every alias and enforce a hard cap on the inference server as well. Omit weights for equal shares. Identical reloads preserve capacity. Drain before changing or removing a busy pool.

Local DLA uses authenticated identity transiently to derive a pool-specific keyed digest. It drops caller counts on release and queue history when the backlog clears. It adds no caller logs or external storage. Explicit weight mappings can themselves contain identifying labels. Review existing proxy and provider logging separately.

Without a matching pool, the request follows the normal proxy path. Pool names and aliases must be unique. The slot and queue limits each accept integers from 1 to 256. The wait limit accepts 1 to 300 seconds. The example shows the default queue and wait limits. A full queue or expired wait returns HTTP 429. Clients should back off and add jitter to retries.

The default grouping is `key`. Each authenticated key gets its own share. The weight lookup uses its administrator-assigned key alias. Use `user` or `team` with authenticated user or team IDs to share capacity across several keys. Only use weight labels controlled by a trusted administrator. Missing identities share one default group. The default weight is 1. Define reusable levels with integer weights from 1 to 100. Both the default and each override accept a level name or an integer. Unknown level names fail configuration validation. Request metadata and the OpenAI `user` field do not select weights.

## Ordering

A caller competes while it has work waiting. Subtract running requests belonging to callers with no further demand from the slot budget. Each competing caller's target is the remaining budget multiplied by its weight and divided by the sum of all competing weights. Inactive accounts take no share.

For example, a single busy team can use all four slots. With both interactive and batch backlogged, their targets are three and one. If research joins too, their targets become two, two thirds, and one and a third. When an account stops sending work, others can use its share as soon as occupied slots free up.

Each caller queues in arrival order. The largest missing whole share is filled first. For ties and fractional shares, the caller with less weighted service wins, then the earlier arrival. Each admission counts as one divided by the caller's weight. New competitors start at the minimum current service. A request waiting half its timeout takes precedence to limit starvation. Running requests are never preempted for fairness. Weights do not guarantee token throughput, completion order, or a specific start ratio when request lengths differ.

## Operations and limits

This applies to the proxy's four chat completion routes, including Azure-style paths, after model alias resolution. It counts requests through response completion. Retries and fallbacks stay charged to the original pool. Keep fallbacks within a pool. Other endpoints, direct backend clients, detached inference after disconnect, and multiple provider calls within one request can exceed the physical capacity. Configure a server-side concurrency limit as well.
