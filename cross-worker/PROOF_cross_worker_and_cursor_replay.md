# Cross-worker continuation and identical-cursor replay, stable and LTS pagination backports

Verification only. No production source, test, or candidate branch was changed. Every gateway ran from an unmodified checkout of the exact SHA (`results/<leg>.workers.txt` records the SHA, 0 modified tracked files, and worker PIDs)

| Leg | SHA | Workers A / B (PIDs) |
|---|---|---|
| stable base | `5da7b2353e560e137bfff716fa7247692fed7883` | 223910 / 223911 |
| stable head (#55377) | `ed22d63f32bc31fb27cc2af3f3dbce632226500d` | 225614 / 225615 |
| LTS base | `3961ecf4edb94aebe06069afb3422c1d922ce155` | 227158 / 227159 |
| LTS head (#55384) | `5c378d0509914200cf089107a5a86b54b20f08ea` | 228643 / 228644 |

## How a request is tied to a worker

`scripts/driver_xworker.py` runs each page exchange (initialize, notifications/initialized, one list call) on one keep-alive TCP connection, with the HTTP pool limited to one connection. It reads the kernel socket table (`ss -tnpH state established`) before and after the exchange and takes the PID of the gateway process that holds the server end of that connection. It reconnects until the wanted worker has accepted the connection, and asserts the connection and PID did not change during the exchange. The gateway is not instrumented. The PIDs match the uvicorn "Started server process" PIDs in each gateway log. The derived client IP is the TCP source address (127.0.0.1 = A, 127.0.0.2 = B with the same visible servers, 127.0.0.3 = hides the internal server)

Setup per leg is `scripts/xw_leg.sh`: own Postgres database, own Redis on 6421 used for both router and coordination Redis, synthetic upstream on 4195, one gateway with 2 workers on 4421, two virtual keys, then teardown. Stable used `start_gateway.sh` and LTS used `start_gateway_noreload.sh` (reload mode ignores the worker count on the LTS line). Legs ran one at a time

## Results

Every row held identically for all four methods: `tools/list`, `prompts/list`, `resources/list`, `resources/templates/list`. Worker order is shown as A/B, the PIDs per step are in `results/<leg>.txt` and `results/<leg>.jsonl`

| Scenario | Worker per step | Stable base | Stable head | LTS base | LTS head |
|---|---|---|---|---|---|
| Page 1 then continuation, same IP | A, B | continues | continues | continues | continues |
| Same cursor replayed, same IP | B, B, A | same ordered items, same has-next, same following page | same | same | same |
| Page 1 from IP A, continuation from IP B, same visible servers | A, B | rejected `-32602` | continues, same items as the same-IP continuation | rejected `-32602` | continues, same items |
| That cursor replayed from IP B | B, A | rejected both times | same items and has-next both times | rejected both times | same items and has-next both times |
| Full walk, same IP | A, B, A | 3 pages, 10 items, 10 unique | same | same | same |
| Full walk, IP alternating A/B per page | A, B, A | stops at page 2 with `-32602` | 3 pages, 10 items, 10 unique | stops at page 2 with `-32602` | 3 pages, 10 items, 10 unique |
| Another caller presents the cursor | A, B | rejected | rejected | rejected | rejected |
| Continuation from an IP that hides a server | A, B | rejected | rejected | rejected | rejected |

Base and head outputs differ only in the three changed-IP, same-visible-servers scenarios, on both lines

## Notes and limits

A replay of the same cursor returns the same ordered items and the same has-next value, and the page after the original equals the page after the replay. The next-cursor string itself differs between replays on base and head of both lines. This is recorded as observed and was not investigated

"Following page" for the replay check was fetched on the other worker (after the original on A, after the replay on B)

Not covered here: more than two workers, replay after cursor expiry, and upstream call counts for the rejected rows in this run (those counts were recorded in the earlier per-line proofs)
