# U6 approver proposal (2026-12-02)

Status: PROPOSAL ONLY. No row below is approved. [用户裁定 2026-12-05：ruling 57] The user is the sole approver for every role, so `docs/parity/approvers.toml` now names the user alone (`approvers = ["aidenpan"]`, the git author name). Approving or rejecting each row below is still the user's decision (P12 plan U6, OD-10): the "User approval" column reads `pending` until the user writes `approved` or `rejected` in it. Source: block 4 of the P12 parity ledger (`.superpowers/sdd/2026-11-06-rust-rewrite-p12-parity-launch/progress.md`, "Block 4"), re-checked against the tree at `989c3bd317`. Nothing was run.

How to read it: each row is a design appendix row currently marked 待核实 or 不适用 that has no waiver and no `[设计方决定]` marker, so rule R4 reports it. "Proposal" is what the evidence supports; "approve" means the user (or a listed approver) accepts the reason. With a single listed approver that person may be the proposer, the approver and the committer of a waiver, and the recorder and reviewer of a batch (adr_050 decision 7, `Approvers::holds_every_role`). If a second approver is ever listed, the old rule returns: three different people per batch and waiver, and the proposer of a waiver cannot be its approver (go-live checklist items 11 and 12). Rows marked `n/a, no waiver` are re-binds, pending lanes or withdrawn waivers and need no signature.

Counts: 79 待核实 rows (section 1), 14 不适用 rows without a marker (section 2), 2 new 不适用 proposals (section 3). Section 4 records the P10 access-groups `group_budget` proposal. Eleven of the 79 rows are not 不适用 proposals: they are marked "re-bind" or "decide".

## 1. Rows marked 待核实 (79)

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| `A1:agentcore` | re-bind (not 不适用) | served as an A2A bridge agent, crates/infra-a2a/src/bridges/agentcore.rs:234; the provider-ledger row is stale | n/a, no waiver |
| `A1:anthropic_text` | 不适用 (waiver) | the anthropic adapter serves no text completion route | pending |
| `A1:assemblyai` | 不适用 (waiver) | transcript API is an async job outside the engine and the gateway chat docs show a raw key | pending |
| `A1:azure_ai/agents` | 不适用 (waiver) | the five P9 bridges (langgraph, langflow, databricks, watsonx, agentcore) do not include it; the response shape is unconfirmed | pending |
| `A1:azure_ai/doc-intelligence` | 不适用 (waiver) | async analyze job answers 202 with an Operation-Location header, outside the engine job shape | pending |
| `A1:bing_grounding` | 不适用 (waiver) | an agent tool, no standalone search endpoint | pending |
| `A1:chatgpt` | 撤回 waiver（[用户裁定 2026-12-04：ruling 28] 已实现，台账为 implemented，live 待凭证） | — | n/a, no waiver |
| `A1:cursor` | 不适用 (waiver), pending design | the three cursor routes have no design text (P4 OD-2, held for the design owner); they are refused with 400 by `api_http::passthrough_routes::builtin_provider_routes_without_a_readable_model_are_refused_before_any_upstream_call` | pending |
| `A1:databricks_agent` | re-bind (not 不适用) | served as an A2A bridge agent, crates/infra-a2a/src/bridges/databricks_agent.rs:176 | n/a, no waiver |
| `A1:duckduckgo` | 不适用 (waiver) | no official search API | pending |
| `A1:e2b` | re-bind (not 不适用) | sandbox-runner backend exists, crates/sandbox-runner/src/backend/e2b.rs:1 (P7); the row says "other phase, accept when it lands" | n/a, no waiver |
| `A1:gdc` | 不适用 (waiver) | prediction paths and JSON were not read | pending |
| `A1:github_copilot` | 撤回 waiver（[用户裁定 2026-12-04：ruling 28] 已实现，台账为 implemented，live 待凭证） | — | n/a, no waiver |
| `A1:google_pse` | 不适用 (waiver) | closed to new customers and ends 2027-01-01, endpoint unconfirmed | pending |
| `A1:langflow` | re-bind (not 不适用) | served as an A2A bridge agent, crates/infra-a2a/src/bridges/langflow.rs:92 | n/a, no waiver |
| `A1:langgraph` | re-bind (not 不适用) | served as an A2A bridge agent, crates/infra-a2a/src/bridges/langgraph.rs:117 | n/a, no waiver |
| `A1:manus` | 撤回 waiver（[用户裁定 2026-12-04：ruling 28] 已实现，台账为 implemented，live 待凭证） | — | n/a, no waiver |
| `A1:microsoft_365_copilot` | 撤回 waiver（[用户裁定 2026-12-04：ruling 28] 已实现，台账为 implemented，live 待凭证） | — | n/a, no waiver |
| `A1:milvus` | 不适用 (waiver) | vector port shape unverified, ruled not implemented | pending |
| `A1:mongodb` | 不适用 (waiver) | no HTTP or JSON route, the Data API is end of life | pending |
| `A1:nvidia_riva` | 不适用 (waiver) | no usable official documentation | pending |
| `A1:opencode_go` | 不适用 (waiver) | per-model protocol selection needs engine support, awaiting a ruling | pending |
| `A1:opensandbox` | re-bind (not 不适用) | sandbox-runner backend exists (crates/sandbox-runner/src/backend/code_sandbox.rs:2 names it; fake in tests/test_suite/src/fake_opensandbox.rs) | n/a, no waiver |
| `A1:opensearch` | 不适用 (waiver) | vendor pages returned navigation only | pending |
| `A1:pg_vector` | 不适用 (waiver) | SQL only | pending |
| `A1:pydantic_ai_agents` | 不适用 (waiver) | no adapter or bridge exists; a Pydantic AI agent that speaks A2A registers as an ordinary A2A agent (P9 Task 28), so no provider row is needed | pending |
| `A1:reducto` | 不适用 (waiver) | the reference gateway has no reducto implementation (litellm/llms/reducto holds an empty module) and no vendor documentation was read | pending |
| `A1:s3_vectors` | 不适用 (waiver) | vector port shape unverified, ruled not implemented | pending |
| `A1:sagemaker_chat` | 不适用 (waiver) | the sagemaker adapter serves the TGI payload only and this variant is not implemented | pending |
| `A1:sagemaker_nova` | 不适用 (waiver) | the sagemaker adapter serves the TGI payload only and this variant is not implemented | pending |
| `A1:scaledown` | 不适用 (waiver) | vendor documents no chat endpoint, only /compress/raw/, compression belongs to P8 | pending |
| `A1:soniox` | 不适用 (waiver) | REST plus websocket, outside the engine | pending |
| `A1:text-completion-codestral` | 不适用 (waiver) | the FIM endpoint answers a chat-shaped body for a completion and the completions protocol has no response mapper for it | pending |
| `A1:transcribe` | pending lane (not 不适用) | the coordinator ruled on 2026-12-02 that it is built, not waived: lane `feature/transcribe-usage`, against the Python reference; no AWS Transcribe usage parser exists in the tree yet (only `polly.rs:325 transcribe`) | n/a, no waiver |
| `A1:valkey` | 不适用 (waiver) | FT.SEARCH over the Redis protocol | pending |
| `A1:vertex_ai/agent_engine` | 不适用 (waiver) | same: no bridge, response and stream shapes unconfirmed | pending |
| `A1:vertex_ai_beta` | 不适用 (waiver) | the vertex adapter has no v1beta1 route selection | pending |
| `A2-g27:POST /management/v1/teams/{team_id}/members/bulk_delete` | 不适用 (waiver) | one DELETE per membership; the bulk form of members is the addition only (design 8.11.2) | pending |
| `A2-g27:POST /management/v1/teams/{team_id}/members/bulk_update` | 不适用 (waiver) | one PATCH per membership; the bulk form of members is the addition only (design 8.11.2) | pending |
| `A2-g27:POST /management/v1/users/bulk_delete` | 不适用 (waiver) | one DELETE per user; the bulk forms of users are creation and update (design 8.11.2) | pending |
| `A2-g27:GET /team/metadata_schema` | 不适用 (waiver) | a team has typed fields, not free-form metadata, so there is no schema to describe (design 8.11.2) | pending |
| `A2-g27:POST /team/permissions_bulk_update` | 不适用 (waiver) | the permissions of a plain member are a read-only static set per role (OD-19) | pending |
| `A2-g27:POST /team/permissions_update` | 不适用 (waiver) | the permissions of a plain member are a read-only static set per role (OD-19) | pending |
| `A2-g27:POST /team/{team_id}/member/{user_id}/reset_budget` | 不适用 (waiver) | budget periods are calendar-aligned in UTC (design 8.2), there is no manual period reset; a credit goes through budget-adjustments | pending |
| `A2-g28:DELETE /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | pending |
| `A2-g28:GET /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | pending |
| `A2-g28:PUT /access_group/{access_group}/budget` | 不适用 (waiver) | an access group holds no limit; limits live on the grantee and in limit-policy templates (design 8.11.2) | pending |
| `A2-g28:POST /credentials/migrate-encryption` | 不适用 (waiver) | KEK rotation is system/kek (design 8.13), not a per-request migration | pending |
| `A2-g28:GET /credentials/migrate-encryption/check` | 不适用 (waiver) | KEK rotation is system/kek (design 8.13), not a per-request migration | pending |
| `A2-g29:DELETE /schedule/model_cost_map_reload` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog], not a runtime schedule (P1) | pending |
| `A2-g29:POST /schedule/model_cost_map_reload` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog], not a runtime schedule (P1) | pending |
| `A2-g29:GET /schedule/model_cost_map_reload/status` | 不适用 (waiver) | the refresh interval is bootstrap configuration [catalog]; job runs are read from job-runs | pending |
| `A2-g33:POST /global/spend/refresh` | 不适用 (waiver) | rollups are refreshed inside the settlement transaction | pending |
| `A2-g33:POST /global/spend/reset` | 不适用 (waiver) | the ledger is immutable (design 8.7) | pending |
| `A2-g34:GET /budget/settings` | 不适用 (waiver) | the fields of a budget are the LimitPolicy type of the OpenAPI document, there is no separate field listing | pending |
| `A2-g38:GET /cache/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | pending |
| `A2-g38:POST /cache/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | pending |
| `A2-g38:POST /cache/settings/test` | 不适用 (waiver) | replaced by bootstrap configuration, connection test via POST /admin/v1/system/dependencies:test (design 8.11.9) | pending |
| `A2-g38:GET /coordination_redis/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | pending |
| `A2-g38:POST /coordination_redis/settings` | 不适用 (waiver) | replaced by bootstrap configuration, read-only status via GET /admin/v1/system/dependencies (design 8.11.9) | pending |
| `A2-g38:POST /coordination_redis/settings/test` | 不适用 (waiver) | replaced by bootstrap configuration, connection test via POST /admin/v1/system/dependencies:test (design 8.11.9) | pending |
| `A2-g42:GET /config/field/info` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:GET /config/list` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:POST /config/update` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:GET /config/yaml` | 不适用 (waiver) | replaced by typed resources or bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:DELETE /config_overrides/cyberark` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:POST /config_overrides/cyberark` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:DELETE /config_overrides/hashicorp_vault` | 不适用 (waiver) | replaced by bootstrap configuration (design 8.11.9) | pending |
| `A2-g42:POST /config_overrides/hashicorp_vault` | 不适用 (waiver) | infrastructure connection, read-only status only (design 8.11.9) | pending |
| `A2-g49:GET /debug/asyncio-tasks` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /debug/memory/details` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:POST /debug/memory/gc/configure` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /debug/memory/summary` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /debug/report` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:POST /lazy/warm/{name}` | 不适用 (waiver) | Python lazy route loading, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /memory-usage` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /memory-usage-in-mem-cache` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /memory-usage-in-mem-cache-items` | 不适用 (waiver) | Python interpreter introspection, no Rust counterpart (OD-8) | pending |
| `A2-g49:GET /otel-spans` | 不适用 (waiver) | replaced by the OpenTelemetry backend (OD-8) | pending |

## 2. Rows marked 不适用 without a `[设计方决定]` marker (14)

Each row says 不适用 in the design appendix but carries no marker and no waiver, so R4 reports it.

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| `A2-g01:POST /queue/chat/completions` | 不适用 (waiver) | Python-only queue shim; chat completions are served by the engine directly | pending |
| `A2-g40:GET /liteadmin/slack/connect/{token}` | 不适用 (waiver) | `liteadmin` is the [ENT] control plane, outside this repository | pending |
| `A2-g40:POST /liteadmin/slack/connect/{token}` | 不适用 (waiver) | same: [ENT] Slack connect flow | pending |
| `A3.5:custom` | 不适用 (waiver) | Python `custom` provider class hook; no Rust plugin loading by design | pending |
| `A3.10:4` | 不适用 (waiver) | Python-runtime-only item in the A.3.10 list | pending |
| `A3.10:15` | 不适用 (waiver) | same | pending |
| `A3.10:16` | 不适用 (waiver) | same | pending |
| `A4:Python SDK（import litellm）` | 不适用 (waiver) | the rewrite ships a gateway and CLI, not a Python package | pending |
| `A4:lite autoroute start/stop（本机临时 proxy）` | 不适用 (waiver) | local temporary proxy of the Python CLI; `litellm-server` is run directly | pending |
| `A4:litellm-core 打包` | 不适用 (waiver) | Python wheel packaging | pending |
| `A4:litellm-proxy-extras（Prisma 迁移 SQL 包）` | 不适用 (waiver) | Prisma migrations replaced by `scripts/schema.sql` rebuild | pending |
| `A4:Helm migrations-job` | 不适用 (waiver) | no migration job; schema is applied from `scripts/schema.sql` | pending |
| `A4:liteadmin（[ENT]）` | 不适用 (waiver) | [ENT] product, separate repository | pending |
| `A4:CloudFormation 部署栈（[ENT]）` | 不适用 (waiver) | [ENT] deployment artifact, separate repository | pending |

The A3.10 reasons are inferred from the row ids only; the approver should confirm the three rows against the design text before signing.

## 3. New 不适用 proposals (2)

| Row | Proposal | One-line reason | User approval |
|---|---|---|---|
| A.3.6 `responses_api_deployment` | 不适用 (waiver) | the gateway owns Responses API state (design 8.15), so a deployment-pinned responses store has no counterpart | pending |
| A.3.4 Redis batch | 不适用 (waiver) | design 8.2 requires one round trip per decision; a batched Redis pipeline contradicts it | pending |

## 4. P10 access-groups `group_budget`

Proposed 不适用: design 8.11.2 puts limits on the grantee (key, team, user), not on the access group, so a group-level budget has no counterpart. Needs the same waiver and approvers as the rows above.

## 5. Rows to re-bind rather than waive

These look implemented in the merged tree; waiving them would hide working code. Re-bind them in the P12 ledger instead (section 1 marks them "re-bind"; the P12 ledger rows are bound to the code by the status correction section): `agentcore`, `langgraph`, `langflow`, `databricks_agent` (A2A bridges under `crates/infra-a2a/src/bridges/`), `e2b` and `opensandbox` (sandbox-runner backends). `transcribe` is a pending lane (`feature/transcribe-usage`, coordinator ruling 2026-12-02), so it gets no waiver. `cursor` waits for the design owner.

Not verified: nothing was built or run; all file:line citations come from reading the tree at `989c3bd317`.

## 6. How an approved row becomes a waiver (2026-12-05)

Nothing in this section is applied yet. When the user writes `approved` in a row, the row is copied into `docs/parity/waivers.toml` as one entry; a `rejected` row stays open in the design appendix and keeps blocking the cut-over profile.

```toml
[[waiver]]
row = "<the row id of the table, without backticks>"
reason = "<the one-line reason of the table>"
proposer = "aidenpan"
approver = "aidenpan"
anchor = "<the design section or 不适用 A.1 row that states the reason>"
```

Proposer and approver may both be the user only while `approvers.toml` lists one name (ruling 57). The ratchet then also accepts that the same author commits the entry. Waivers decided by later rulings (44: Gemini img, imgedit and video; 45: codex, gigachat, langfuse, milvus, openai_passthrough and typesafe passthroughs; 49: agent_365) are written by the lanes that carry those rulings and follow the same template.
