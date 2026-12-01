# Review findings at stable `dc13225e` and LTS `6fce52ad`

Verification only. No product source was edited. Production code at these tips is identical to `3365cb32` (stable) and `6900c867` (LTS), and to the later fixture-only heads `f0706ee4` (stable) and `9a9ce11c` (LTS)

Everything here is synthetic. The grant rows, tokens and token endpoint are local test values. No real provider was involved

## 1. Stable Bugbot finding 4750218580, compare-and-swap writes reach a read replica: false positive

Claim: `_user_credential_actions(prisma_client)` is called without `use_writer` for the `update_many` compare-and-swap, so with a read replica the write goes to the reader and misses

Code trace
- Without `use_writer`, `PrismaTableRepository` takes `prisma_client.db`. With a replica configured that is a `RoutingPrismaWrapper`
- `RoutingPrismaWrapper.__getattr__` wraps each model accessor in `_RoutedActions`
- `_RoutedActions.__getattr__` sends a method to the reader only when its name is in `_MODEL_READ_METHODS` (`find_first`, `find_first_or_raise`, `find_many`, `find_unique`, `find_unique_or_raise`, `count`, `group_by`, `query_first`, `query_raw`). `update_many` is not in that set, so it goes to the writer

Runtime check, `review_writer_routing_spy.py`. The product's `RoutingPrismaWrapper`, repository, `record_oauth_scope_refusal` and `store_user_oauth_credential(refreshed_from=...)` run unmodified on top of an external writer and an external reader whose model actions record every call. The reader is enabled and holds no copy of the row, so a write or a read routed to it would be visible

| Step | Stable `dc13225e` | LTS `6fce52ad` |
|---|---|---|
| Reader enabled | True | True |
| `record_oauth_scope_refusal` calls | writer `find_unique`, writer `update_many` | same |
| Refresh save calls | writer `find_unique`, writer `update_many` | same |
| Note kept after refresh save | `['write:b']` | `['write:b']` |
| Calls received by the reader | none | none |

Rerun from a checkout of the tip

```
LITELLM_SALT_KEY=<any test value> PYTHONPATH=$PWD:$PWD/enterprise python review_writer_routing_spy.py litellm.proxy.mcp_server.db                 # stable
LITELLM_SALT_KEY=<any test value> PYTHONPATH=$PWD:$PWD/enterprise python review_writer_routing_spy.py litellm.proxy._experimental.mcp_server.db   # LTS
```

Outputs: `writer_routing_stable_dc13225e.txt`, `writer_routing_lts_6fce52ad.txt`

## 2. LTS Bugbot finding 4750232965, legacy grant without `connected_at` loses a refusal note: confirmed on both lines

`review_legacy_grant_checks.py` runs the product's grant functions against a task database with one synthetic row, a local token endpoint that can be held open, and explicit barriers. The legacy row is a normal grant rewritten without `connected_at`. It still decodes as a valid OAuth grant

| Scenario | Current grant | Legacy grant |
|---|---|---|
| H0 plain refresh | keeps `connected_at` | refresh adds a new `connected_at` |
| H1 refusal reads the row, refresh completes, refusal writes | PASS, note kept | FAIL, note lost |
| H2 refresh in flight, refusal noted, refresh answer arrives | PASS | PASS |
| H3 refusal reads, fresh consent saved, refusal writes | PASS, fresh grant untouched | PASS, fresh grant untouched |
| H4 refresh in flight, fresh consent saved, refresh answer arrives | PASS | PASS |
| H5 two refusals read the same row first | PASS | PASS |

Cause, from the code. `store_user_oauth_credential` always builds the payload with a fresh `connected_at`. `_store_refreshed_oauth_credential` replaces it only when the old grant has one, so a legacy grant gains one on refresh. The retry in `_record_oauth_scope_refusal` then finds no `connected_at` on the grant it read, falls back to comparing whole payloads, sees rotated tokens and treats the row as a different grant

Rerun from a checkout of the tip, with `DATABASE_URL` pointing at a disposable migrated database and `LITELLM_SALT_KEY` set

```
PYTHONPATH=$PWD:$PWD/enterprise python review_legacy_grant_checks.py litellm.proxy.mcp_server.db                 # stable
PYTHONPATH=$PWD:$PWD/enterprise python review_legacy_grant_checks.py litellm.proxy._experimental.mcp_server.db   # LTS
```

Outputs: `legacy_grant_lts_6fce52ad.txt`, `legacy_grant_stable_dc13225e.txt`. The script deletes its row at the end

## 3. Delegated listing test fixture

`test_managed_listing_refused_for_a_scope_notes_it_on_the_callers_grant`, the two delegated cases, fail on both lines at `dc13225e` / `6fce52ad` and at `f0706ee4` / `9a9ce11c` with `None == 'Bearer caller-token'`

`get_tools_page` does not forward `Authorization` from `oauth2_headers` or `raw_headers`. The callers one layer up build `extra_headers` with `client_forwarded_authorization_headers(...)` and pass that in. With the delegated argument replaced by `extra_headers={"Authorization": "Bearer caller-token"}` in a temporary untracked copy of the test file on LTS `9a9ce11c`, all 4 cases pass. This is a test input problem, not a production gap
