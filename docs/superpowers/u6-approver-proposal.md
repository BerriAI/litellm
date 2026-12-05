# U6 approver proposal (2026-12-02, refreshed 2026-12-06)

Status: refreshed against the merged tree at `e4bbc59ed1` (all 17 final lanes, rulings 44-68), nothing built or run. [用户裁定 2026-12-05：ruling 57] The user is the sole approver for every role, so `docs/parity/approvers.toml` names the user alone (`approvers = ["aidenpan"]`, the git author name). [用户裁定 2026-12-05：ruling 65] The proposal is refreshed against the merged tree and batch-approved: every 不适用 (waiver) row reads `approved` in the "User approval" column and has its entry in `docs/parity/waivers.toml`; a row whose proposal is "decide" is not approved and goes back to the coordinator, who asks the user one question at a time. Source: block 4 of the P12 parity ledger (`.superpowers/sdd/2026-11-06-rust-rewrite-p12-parity-launch/progress.md`, "Block 4"), first checked at `989c3bd317`, re-checked against `e4bbc59ed1`.

How to read it: each row is a design appendix row currently marked 待核实 or 不适用 that has no waiver and no `[设计方决定]` or `[用户决定]` marker, so rule R4 (or R2 for a 待核实 row) reports it. "Proposal" is what the evidence supports; "approve" means the user accepts the reason. With a single listed approver that person may be the proposer, the approver and the committer of a waiver, and the recorder and reviewer of a batch (adr_050 decision 7, `Approvers::holds_every_role`). If a second approver is ever listed, the old rule returns: three different people per batch and waiver, and the proposer of a waiver cannot be its approver (go-live checklist items 11 and 12). A waiver never hides a metered unit without a price or a security refusal; such a row is "decide".

Counts at `e4bbc59ed1`: 35 待核实 rows (section 1), 16 不适用 rows without a marker (section 2), 2 new 不适用 proposals that are now "decide" (section 3), and the P10 access-groups `group_budget` write half (section 4). At `989c3bd317` the counts were 79, 14, 2 and 1; section 5 lists what was dropped and why.

The rows of section 1 are flipped from 待核实 to 不适用 in the design appendix with the waiver's reason, because the gate reads the waiver only for a 不适用 row (`xtask/src/parity/gate.rs` `reason_findings`); a 待核实 row stays open (R2) whatever waivers.toml holds.

## 1. Rows marked 待核实 (35)

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| `A1:pydantic_ai_agents` | 不适用 (waiver) | no adapter or bridge exists for this provider; a Pydantic AI agent that speaks A2A registers as an ordinary A2A agent (POST /v1/agents, served by POST /a2a/{agent_id}/message/send), so no provider row is needed | approved |
| `A2-g27:POST /management/v1/teams/{team_id}/members/bulk_delete` | 不适用 (waiver) | one DELETE per membership; the bulk form of members is the addition only (design 8.11.2) | approved |
| `A2-g27:POST /management/v1/teams/{team_id}/members/bulk_update` | 不适用 (waiver) | one PATCH per membership; the bulk form of members is the addition only (design 8.11.2) | approved |
| `A2-g27:POST /management/v1/users/bulk_delete` | 不适用 (waiver) | one DELETE per user; the bulk forms of users are creation and update (design 8.11.2) | approved |
| `A2-g27:GET /team/metadata_schema` | 不适用 (waiver) | a team has typed fields, not free-form metadata, so there is no schema to describe (design 8.11.2) | approved |
| `A2-g27:POST /team/permissions_bulk_update` | 不适用 (waiver) | the permissions of a plain member are a read-only static set per role (OD-19) | approved |
| `A2-g27:POST /team/permissions_update` | 不适用 (waiver) | the permissions of a plain member are a read-only static set per role (OD-19) | approved |
| `A2-g27:POST /team/{team_id}/member/{user_id}/reset_budget` | 不适用 (waiver) | budget periods are calendar-aligned in UTC (design 8.2), there is no manual period reset; a credit goes through budget-adjustments | approved |
| `A2-g28:DELETE /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | approved |
| `A2-g28:GET /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | approved |
| `A2-g28:PUT /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | approved |
| `A2-g28:POST /credentials/migrate-encryption` | 不适用 (waiver) | KEK rotation is system/kek (design 8.13), not a per-request migration | approved |
| `A2-g28:GET /credentials/migrate-encryption/check` | 不适用 (waiver) | KEK rotation is system/kek (design 8.13), not a per-request migration | approved |
| `A2-g29:DELETE /schedule/model_cost_map_reload` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog], not a runtime schedule (P1) | approved |
| `A2-g29:POST /schedule/model_cost_map_reload` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog], not a runtime schedule (P1) | approved |
| `A2-g29:GET /schedule/model_cost_map_reload/status` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog]; job runs are read from job-runs | approved |
| `A2-g33:POST /global/spend/refresh` | 不适用 (waiver) | rollups are refreshed inside the settlement transaction | approved |
| `A2-g33:POST /global/spend/reset` | 不适用 (waiver) | the ledger is immutable (design 8.7) | approved |
| `A2-g34:GET /budget/settings` | 不适用 (waiver) | the fields of a budget are the LimitPolicy type of the OpenAPI document, there is no separate field listing | approved |
| `A2-g38:GET /cache/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | approved |
| `A2-g38:POST /cache/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | approved |
| `A2-g38:POST /cache/settings/test` | 不适用 (waiver) | replaced by bootstrap configuration, connection test via POST /admin/v1/system/dependencies:test (design 8.11.9) | approved |
| `A2-g38:GET /coordination_redis/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | approved |
| `A2-g38:POST /coordination_redis/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | approved |
| `A2-g38:POST /coordination_redis/settings/test` | 不适用 (waiver) | replaced by bootstrap configuration, connection test via POST /admin/v1/system/dependencies:test (design 8.11.9) | approved |
| `A2-g42:POST /config/field/delete` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:GET /config/field/info` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:POST /config/field/update` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:GET /config/list` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:POST /config/update` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:GET /config/yaml` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:DELETE /config_overrides/cyberark` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:POST /config_overrides/cyberark` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:DELETE /config_overrides/hashicorp_vault` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | approved |
| `A2-g42:POST /config_overrides/hashicorp_vault` | 不适用 (waiver) | infrastructure connection, read-only status only (design 8.11.9) | approved |

The A2 reasons are the dispositions of the parity fixtures under `tests/test_suite/fixtures/admin/parity/` (each route is `not_applicable` there, `api_http`/`http_identity` admin parity tests check every fixture row is a row of appendix A.2); none of the routes is served by `crates/api-http/src` (the cache module states that `cache/settings` and `coordination_redis/settings` have no write route, `crates/api-http/src/admin/cache.rs:3`). Two g42 rows are new since `989c3bd317`: `POST /config/field/delete` and `POST /config/field/update` (design appendix A.2, "2026-12-05 收尾核对"). `A1:pydantic_ai_agents` stays the one A.1 row in 待核实 (design A.1 row, ledger `tests/test_suite/fixtures/provider_ledger.toml` `pydantic_ai_agents` is `n/a`, deferred to P9); the A2A registry it was deferred to is accepted (appendix A.2 A2A / Agents rows `POST /v1/agents` and `POST [/v1]/a2a/{agent_id}/message/send`). The public catalog still lists a "Pydantic AI" agent type (`crates/app/data/public/agent_create_fields.json:193`, served verbatim by `crates/app/src/admin/public_catalog.rs:31`); its form is the plain A2A form (`use_a2a_form_fields`), recorded here as a note, not a blocker.

## 2. Rows marked 不适用 without a marker (16)

Each row says 不适用 in the design appendix but carries no marker and no waiver, so R4 reports it.

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| `A2-g01:POST /queue/chat/completions` | 不适用 (waiver) | P3, D15: replaced by /v1/chat/completions with litellm.priority; queueing is in P9 (design 8.24.8) | approved |
| `A2-g40:GET /liteadmin/slack/connect/{token}` | 不适用 (waiver) | not ported: external Slack admin-agent bridge (design 8.17.4 table B) | approved |
| `A2-g40:POST /liteadmin/slack/connect/{token}` | 不适用 (waiver) | not ported: external Slack admin-agent bridge (design 8.17.4 table B) | approved |
| `A2-g48:MOUNT /_next` | 不适用 (waiver) | Next.js build output prefix; the console is a Vite build under /ui/assets | approved |
| `A2-g48:MOUNT /litellm-asset-prefix/_next` | 不适用 (waiver) | Next.js build output prefix; the console is a Vite build under /ui/assets | approved |
| `A3.5:custom` | 不适用 (waiver) | the legacy user Python secret manager class: the gateway runs no user Python (design 2.4), ADR-031 replaces user code with webhook and CEL, and secret reads are on the startup critical path, so no webhook secret backend is offered | approved |
| `A3.10:4` | 不适用 (waiver) | reset_budget: a new calendar period creates a new budget_accounts row (the deterministic id of D4 includes period_start), so no reset job exists; a credit goes through budget-adjustments (design 8.11.3) | approved |
| `A3.10:15` | 不适用 (waiver) | update_spend: the settlement transaction writes spend_events, spend_rollups and budget_accounts synchronously (design 8.7, D22), so there is no spend buffer queue | approved |
| `A3.10:16` | 不适用 (waiver) | update_daily_tag_spend: the tag rollup is written in the settlement transaction (scope_type = tag, scope_id is a TagId, D22) | approved |
| `A4:Python SDK（import litellm）` | 不适用 (waiver) | zero Python (design 2.4); an in-process SDK would create a second routing and billing path (design 2.2, 2.3) | approved |
| `A4:lite autoroute start/stop（本机临时 proxy）` | 不适用 (waiver) | the server depends on PG and Redis (design 4.1) and cannot run as a dependency-free temporary process; the capability is served by gateway-side smart routing | approved |
| `A4:litellm-core 打包` | 不适用 (waiver) | a Python package; zero Python, no Python package is published (design 2.2) | approved |
| `A4:litellm-proxy-extras（Prisma 迁移 SQL 包）` | 不适用 (waiver) | no migration mechanism (design 9), the schema is a single SSOT compiled into the binary; no Python package is published; a fresh launch has no history (design 13) | approved |
| `A4:Helm migrations-job` | 不适用 (waiver) | same reason as litellm-proxy-extras: no migration mechanism (design 9), the schema is a single SSOT compiled into the binary and applied by the db-init first-install job | approved |
| `A4:liteadmin（[ENT]）` | 不适用 (waiver) | the capability is covered by the console; enterprise code must not be referenced (design 2.4) | approved |
| `A4:CloudFormation 部署栈（[ENT]）` | 不适用 (waiver) | AWS deployment is covered by the Terraform module (deploy/terraform/aws); enterprise content is not copied | approved |

The two g48 rows are new since `989c3bd317` (P10 Task 35 marked them 不适用 without a marker). The A3.10 reasons are the 依据 column of the A.3.10 table (rows 4, 15, 16), and the A4 reasons are the 理由 column of the A.4 table; the `Helm migrations-job` 理由 cell says 同上, which refers to the `litellm-proxy-extras` row above it.

Open finding outside the waivers: the status cell of every A4 不适用 row reads `不适用（附理由）`, and `附理由` is one of the placeholder reasons of the gate (`PLACEHOLDER_REASONS`, `xtask/src/parity/gate.rs:9`), so R4ReasonPlaceholder still fires for those rows (the seven above and the three marked Moyai, telemetry and Lens rows) until the design cell carries the 理由 text in its parentheses. That is a design edit, left to the coordinator.

## 3. New 不适用 proposals (2), now "decide"

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| A.3.6 `responses_api_deployment` | decide | the design row reads `未开始（归 P4）` (design A.3.6) and the P3 phase note keeps it in P4 (`responses_api_deployment 归 P4`); waiving it would turn planned work into 不适用, which changes design semantics | not approved, back to the coordinator |
| A.3.4 Redis batch | decide | the design row is one row `redis（含 cluster、节点隔离、batch）` in `实现中`; waiving the batch variant needs the row split, and the related legacy `batch_redis_get` is already 不适用 because a prefetch would bypass the authorization check (A.3.3, `[设计方决定]`), a security refusal a waiver may not carry | not approved, back to the coordinator |

## 4. P10 access-groups `group_budget`

Approved through the three `A2-g28 … /access_group/{access_group}/budget` waivers of section 1, which carry the same reason: design 8.11.2 puts limits on the grantee (key, team, user), not on the access group. The console `group_budget` section is a read-only report of `budget-balances?…&resource_kind=access_group` (`console/src/pages/specs/tenancy.ts:135`, test `pages_tenancy::group_budget_is_a_read_only_report_of_the_scopes_access_group_balances`), and A.3.11 `访问组` is 已验收. No appendix row of its own exists, so there is no separate waiver entry. User approval: approved (ruling 65).

## 5. Rows dropped since `989c3bd317`

- 34 A.1 rows are now `实现中` in the design (served; they stay open under R2 until accepted, they are no waiver candidates): agentcore, assemblyai, azure_ai/agents, azure_ai/doc-intelligence, chatgpt, cursor, databricks_agent, duckduckgo, e2b, gdc, github_copilot, google_pse, langflow, langgraph, manus, microsoft_365_copilot, milvus, mongodb, nvidia_riva, opencode_go, opensandbox, opensearch, pg_vector, reducto, s3_vectors, sagemaker_chat, sagemaker_nova, scaledown, soniox, text-completion-codestral, transcribe, valkey, vertex_ai/agent_engine, vertex_ai_beta.
- 2 A.1 rows are 不适用 with a `[用户决定 2026-12-04 第 15、29 条]` marker: anthropic_text (no catalog price for the text models, unpriced admission refused) and bing_grounding (two metered units per call without a catalog price). Both are marker rows, so they need no waiver, and a waiver could not carry them (unpriced metered units).
- 10 A2-g49 rows (`/debug/*`, `/lazy/warm/{name}`, `/memory-usage*`, `/otel-spans`) are 不适用 with a `[用户决定]` marker.
- Rows decided by later rulings carry markers in the design and need no waiver: ruling 44 (Gemini img, imgedit, video are endpoint notes inside A.1 rows), ruling 45 (codex two rows, gigachat, langfuse, milvus, openai_passthrough, typesafe: `[用户决定]`), ruling 49 (A.3.2 `agent_365`: `[用户决定 2026-12-05 第 49 条]`).

## 6. How an approved row becomes a waiver

Each approved row is one entry of `docs/parity/waivers.toml` (parser `parse_waivers`, `xtask/src/parity/ledger.rs:217`; fields `row`, `reason`, `proposer`, `approver`, `anchor`, all non-empty, no other field):

```toml
[[waiver]]
row = "<the row id of the table, without backticks>"
reason = "<the one-line reason of the table>"
proposer = "aidenpan"
approver = "aidenpan"
anchor = "<the design section, fixture or test that states the reason>"
```

Proposer and approver may both be the user only while `approvers.toml` lists one name (ruling 57); the ratchet then also accepts that the same author commits the entry (`waiver_findings`, `xtask/src/parity/ratchet.rs:126`). A `rejected` row would stay open in the design appendix and keep blocking the cut-over profile.
