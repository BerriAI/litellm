# ADR 010: Offline replay acceptance gate: scope, oracles, thresholds, and waivers

Status: Accepted

## Context

Design §13 cut-over gate 4 and §17 (last item: the coverage, deviation thresholds, and comparison fields of offline replay are frozen in the planning stage); design §11 (recordings, `LITELLM_TEST_MODE=release`, layered release gate, fault injection without forged provider responses), §6.4 (disjoint `Usage` meters, `Decimal` cost), §6.5 (error mapping table), §8.3 (stream commit point), §8.7.1 (settlement basis matrix), §8.18.3 (endpoint families and their settlement bases), §7.3.2 (provider families), §7.5 (bridge matrix), and the appendix A preamble (every row is a gate; `不适用` needs a reviewed reason). The design §14 list has no number for this decision; it refines the cut-over gates of design ADR-028 ([ADR 006](adr_006_full_replacement_zero_python.md)). Roadmap item P0-R R6. No crate implements it yet; the replay harness is planned inside `tests/test_suite` behind the single test entry

Gate 4 replaces shadow traffic with offline replay of recorded real `(request, upstream response)` pairs, compares routing decisions, error mapping, usage normalization, and cost, and lets an entry over threshold pass only if it is fixed or its reason is recorded in the matrix. The design leaves four things open, and they decide whether the gate can be run at all:

- The comparison baseline. There is no old system to diff against: the project keeps no API, configuration, or database compatibility with Python LiteLLM (capability parity only), runs no Python anywhere (§2.4), has no historical data, and has no production traffic to mirror. So "deviation" needs a baseline that exists without the old system
- The sample set. Appendix A.1 has 215 providers in five families; "all stateless families" needs a cell definition and a minimum count per cell
- What is compared, and which fields are volatile. Comparing bytes would fail on every gateway-generated id and timestamp and would freeze wire details that the project explicitly does not promise
- The numbers. A threshold the user can't compute from a formula is not a gate

## Decision

### 1. Two oracles **[设计方决定]**

Replay compares each sample against two independent sources of truth, neither of which is the old system:

- **O1, the approved expectation (per request, exact)**. Each sample has an `expect.toml` written when the sample is recorded: produced from the first replay, then reviewed field by field against the raw upstream response and the design rules (§6.4 mapping rows, §6.5 table, §8.7.1 and §8.18.3 settlement bases, the protocol's official API reference) by a reviewer other than the recorder. It stores the raw upstream usage totals next to the normalized meters, and the cost as explicit lines `(meter, quantity, catalog field key, unit price, multiplier)` taken from the pinned catalog snapshot. Once approved it is a regression lock: replay must reproduce it exactly
- **O2, the provider's own accounting (per recording batch, aggregate)**. Each recording batch runs on a dedicated credential (or provider project) in a closed time window, and the provider's usage export, and cost export where one exists, for that window is stored with the batch as a reconciliation record. O2 catches what O1 cannot: a mapping or catalog price that the reviewer and the gateway got wrong in the same way

The harness checks two cheap invariants on every sample so that O1 is not purely self-referential: the cost equals the sum of its lines (arithmetic over explicit data; tier selection and field parsing are not re-implemented in test code, so this is not a second price engine), and each mapping row's sum identity holds against the stored raw totals (for example OpenAI `input_uncached + cache_read + cache_write_* = prompt_tokens` and `output_text + output_reasoning = completion_tokens`; Anthropic and Bedrock direct rows map one to one)

### 2. Coverage scope **[设计方决定]**

Offline replay covers the **Call-shape** families of design §8.18.3 table A that need no managed resource: chat, messages, responses (single stateless create, no continuation, no `background`), text_completion, embeddings, images generation/edit/variation, audio transcription/translation, audio speech, moderations, rerank, OCR, search, generateContent/streamGenerateContent, interactions (`background=false`), compact, and the not-billed countTokens and `responses/input_tokens`. Everything that holds state across exchanges (Responses continuation and background, WebSocket Responses, realtime and Live, MCP sessions, files, vector stores and their search, RAG, assistants and runs, containers, evals, skills, batches, fine-tuning, video, passthrough sessions) is covered by the staging rehearsal of section 8, as §13 requires

A **cell** is `(provider p, endpoint family f, mode m)`, where `p` ranges over appendix A.1 rows whose status is not `不适用`, `f` over the Call-shape families above that p declares as a native endpoint in A.1, and `m ∈ {non_stream, stream}` restricted to what p declares for f. Bridged reachability is not multiplied per provider; it is covered by the bridge set below. Minimum samples, each a distinct request (a recording is never duplicated to fill a count):

| Set | Minimum | Formula / content |
|---|---|---|
| Success, sample provider (the 15 providers of §7.3.8) | 10 per cell | Must include, where p × f declares it: tools and parallel tool calls, structured output, image input, reasoning, `n > 1`, a non-standard `service_tier`, max-length input under the context limit |
| Success, other provider | 3 per cell | minimal request; one feature request (tools, image input, or the family's main option); one long input (≥ 8k input tokens for token-metered families) |
| Meter coverage | 1 per `(p, f, meter)` | every priced meter p × f can produce per its §6.4 mapping row or spec (cache read, each cache write TTL, reasoning, audio, image, video, server tool calls, service units) has at least one sample where it is non-zero |
| Tier coverage | 1 per `(p, threshold field)` | every `_above_{N}k_tokens` / `tiered_pricing` band present in the pinned catalog for a recorded model of p has one sample above the lowest threshold |
| Stream truncation | 2 per stream cell | derived from an existing stream recording without new upstream calls: (a) client cancel after the 3rd content event, (b) network truncation of the recorded bytes after the commit point. Expected basis `PartialEvidence` |
| Upstream error, required | 1 per `(p, f, class)` | `auth` (invalid credential → 401/403), `invalid_request` (out-of-range parameter → 400), `model_not_found` (unknown model → 404 or provider equivalent), `context_window` (input over the catalog `max_input_tokens`, token-metered families only; if p truncates instead of rejecting, the sample is recorded as a success with the truncation noted) |
| Upstream error, opportunistic | 0 | 429, 529/overloaded, 5xx, and errors after the commit point. They can't be produced against a real provider without forging responses (§11), so every one observed during recording is kept as a sample, and none is required |
| Gateway-originated error | 1 per `(§6.5 row, client protocol)` | every §6.5 row that a Call request can hit, for each of the OpenAI and Anthropic client protocols, produced by configuration fixtures (budget, grants, rate limit, unbounded cost, payload size) over recorded upstream exchanges |
| Bridges | 1 per lossy row, plus 2 successes per `(bridge, stream mode)` | the 15 bridges of §7.5 (user ruling 72, 2026-12-06: B10 a2a is deleted; a2a reaches only the §8.23.7.1 text contract); the per-row recordings are the ones §7.5.5 already requires |
| Routing | 1 per pattern per client protocol | retry on the same deployment, fallback to the next group, `context_window_fallbacks`, `content_policy_fallbacks`, all candidates cooling down (429/503 with `Retry-After`), wildcard capture; each driven by real recorded error and success exchanges |

The gate's floor is `N_min = Σ_cells n_succ(p) + Σ_(p,f) (|meters(p,f)| + |E_req(p,f)|) + Σ_tiers 1 + 2 × |stream cells| + gateway rows + bridge rows + routing patterns`, computed by the harness from appendix A.1 and the pinned catalog, and printed in the release report next to the actual count

### 3. Sample provenance and recording procedure **[设计方决定]**

- **Only our own recordings**. Every sample is a real exchange between our gateway and a real provider, made with the credentials the user supplies (§11). No third-party datasets, no recordings or cassettes from other projects (including the reference repository's test data), no customer or production data, and no synthesized provider responses. Request content (prompts, documents, images, audio) is authored or generated by the project for testing, and contains no personal data
- **Capture**. Recording runs the live cases of the single test entry with `LITELLM_TEST_MODE=record`, a third mode beside the local default and `release`. The gateway's outbound HTTP layer stores the exact outbound request and the raw upstream response: status, headers, and body, and for streams each received frame in order with its relative arrival offset
- **Isolation**. One batch = one provider, one dedicated credential or provider project, one closed window `[t0, t1]` with no other traffic on that credential, and a quiet period of at least 10 minutes on both sides so the provider export can be cut cleanly. Accounts are list-price, pay-as-you-go; if only a discounted account exists, its discount factor is written into the batch manifest by the reviewer
- **Redaction**. Before commit, authorization headers, cookies, keys in URLs, account, organization, and project ids are replaced by fixed placeholders, and a secret-pattern scan over the recordings fails the build on any hit. Redaction never touches a compared field (section 4)
- **Layout**. `tests/test_suite/fixtures/replay/<provider>/<family>/<mode>/<sample_id>/` holds `request.json` (client request), `exchange.*` (outbound request and upstream response, one per attempt), and `expect.toml`; each batch has `manifest.toml` with batch id, window, gateway tip SHA, pinned `price_version`, provider, credential label (never the secret), recorder, reviewer, and the reconciliation record. A sample is at most 8 MiB
- **Freshness**. At the cut-over run every cell must have been recorded within the previous 90 days; the nightly live canary of §11 covers drift inside that window
- **Re-recording**. If replay finds no recorded exchange that matches an outbound request (section 4, F2), the sample fails; an intended change to the outbound request is accepted only by re-recording the sample, which also re-opens its expectation review and voids its waivers

### 4. Comparison fields

The replay harness starts the gateway under the single test entry, loads the configuration fixture of the sample, serves recorded exchanges from a local replay upstream (frames in recorded order; delays compressed, order kept), pins `Clock` to the recorded `t0` of the exchange and replaces `IdGen` (the only replaceable ports, §11; the pinned clock keeps `off_peak_pricing` and budget periods stable), sends the client request, and reads usage, cost, and settlement from the ledger through the management spend API (§8.11.8). Fixtures use only deterministic routing (single candidate, priority order, explicit fallback chains); randomized strategies stay in the domain router tests of §11

Comparison is on parsed values, never bytes: JSON key order and whitespace, SSE framing, and chunk boundaries are ignored except where F9 says otherwise.

| Field | What is compared |
|---|---|
| F1 routing | the attempt sequence `[(attempt_index, deployment_id, upstream status)]`, the served model group, and `x-litellm-model-group`, `x-litellm-deployment`, `x-litellm-fallback` |
| F2 outbound match | every outbound request matches exactly one recorded exchange by `(deployment, method, path, canonical body)` with section 4 volatile fields removed; an unmatched request or an unused recorded exchange fails |
| F3 status | HTTP status code, exactly (the class follows from it) |
| F4 error | protocol error `type` and `code` per the §6.5 table for the client protocol; for upstream errors, the mapped status and type. `message` text is not compared |
| F5 structure | the set of JSON paths in the response, with array indices normalized to `[]`, after removing the volatile list; plus the lengths of `choices`, `content`, `output`, `tool_calls`, `data`, and embedding vectors; plus these values: `finish_reason` / `stop_reason` / `status`, `role`, `model`, text content, tool call names, tool call arguments (JSON-equal), embedding numbers (equal after decoding, same dimension), `service_tier` |
| F6 usage | the ledger `Usage` meter by meter (every token field, every `service` unit, `server_tool_calls`, `requests`, `service_tier`, `region_class`, `usage_source`), and the usage block the client receives |
| F7 cost | the ledger cost as a `Decimal`, compared numerically (scale-insensitive), and the `price_version` equals the batch's pinned version. `x-litellm-response-cost` equals the ledger total |
| F8 settlement | `settlement_basis`; for `PartialEvidence` also the stored evidence (observed input, forwarded output tokens, `safety_factor`, abort reason); for `ProvenZero` the status code that the spec's `proven_zero` set matched |
| F9 stream sequence | (a) the event-type sequence after collapsing consecutive deltas of the same type and index into one `delta+` equals the expectation; (b) the concatenated delta content per choice, content block, or output item equals the expectation; (c) no event reaches the client before the commit point except as §8.3 allows, and a pre-commit failure shows no meta event; (d) exactly one terminal event, last: `[DONE]` for successful OpenAI chat and none after a post-commit error, `message_stop` or `event: error` for messages, `response.completed` / `response.failed` / `response.incomplete` for responses; (e) a usage chunk is present iff the client asked for it; (f) Responses `sequence_number` starts at 0 and increases by 1 |
| F10 headers | presence of `x-request-id`; `Retry-After` on 429/503 is an integer ≥ 0; rate-limit headers present when a rate limit is configured |

**Volatile list** (frozen; values are never compared; presence is compared unless marked "presence ignored"):

- gateway-generated identifiers: top-level `id` of every response object, Responses `id` and `output[].id`, `item_id`, message and batch ids, tool call ids the gateway synthesizes when bridging, and every AEAD-encoded source id (§8.3)
- time fields: `created`, `created_at`, `completed_at`, `expires_at`, `started_at`, `failed_at`, `cancelled_at`; presence and numeric type are still checked
- `system_fingerprint`
- opaque upstream state: `encrypted_content`, Anthropic `signature`, `redacted_thinking.data`
- `obfuscation` in OpenAI stream events (presence ignored)
- `error.message` and `error.param` text
- headers other than F1 and F10: `date`, `x-request-id` value, latency and duration headers, provider request ids, `x-ratelimit-*` values (presence ignored when no limit is configured)

Adding a field to this list requires a new ADR that supersedes this one; a field missing from the list is compared

### 5. Deviation thresholds **[设计方决定]**

| Comparison | Threshold |
|---|---|
| Per-request cost vs O1 | `Δc = |c_gw − c_exp| = 0` for every settlement basis. `rust_decimal` multiplication of catalog prices by integer or `Decimal` quantities is exact at these magnitudes, the clock and `price_version` are pinned, and `PartialEvidence` is a deterministic formula (§8.7.1), so any non-zero `Δc` is a defect, not noise |
| Aggregate cost vs O1 | `D = |Σ c_gw − Σ c_exp| / Σ c_exp = 0` per cell and overall; it follows from the row above and is reported as a check of the harness |
| Usage vs O1 | every meter equal, for every sample |
| Structure vs O1 | path set equality `S_gw = S_exp` and the F5 value and length equalities; F1 through F4 and F8 through F10 exact |
| Usage vs O2, upstream-reported meters | per batch and meter: `|Σ u_gw − U_prov| ≤ g × n_lines`, where `g` is the export's rounding granularity for that meter (0 for exports in whole tokens or units) and `n_lines` the number of export rows summed. Samples whose basis is `PartialEvidence` or whose `usage_source = estimated` are excluded from this sum. Where the export lacks a split (for example no cache-write TTL), the coarser sum is compared |
| Usage vs O2, estimated meters (`usage_source = estimated`) | per batch and meter: `|Σ u_est − U_prov| ≤ 0.05 × U_prov` |
| Cost vs O2 | per batch, USD-billed accounts with a cost export and `C_bill ≥ USD 5.00`: `|d × Σ c_gw − C_bill| ≤ n_lines × q / 2 + 0.001 × C_bill`, where `q` is the export's currency quantum and `d` the manifest discount factor (1 for list price). Estimated samples count in the sum and their own tolerance adds `0.05 × Σ c_est`. Below USD 5, for non-USD billing, or without a cost export, cost is not reconciled; the reviewer instead records, per priced field used by the batch, the provider's public price page and the date checked |
| O2 timing | the export is read no earlier than 72 hours after `t1` |

**Allowed usage exceptions**. Usage equals the provider's own count except in three cases, each of which still matches O1 exactly: (1) `usage_source = estimated` (protocols without usage in the stream, §8.7.1 `ContractEstimated`), bounded only in aggregate by the 5% row above; (2) `PartialEvidence`, whose output is `ceil(forwarded × safety_factor)` by design and has no offline truth to compare with; (3) `ContractEstimated` request-determined meters (characters, queries, pages), which equal the request-derived count, and the provider's figure if the provider reports one

### 6. Pass/fail rule

- A **sample** passes iff every applicable field F1 to F10 meets section 5 against O1, or a waiver of section 7 covers exactly the deviating fields of that sample. Replay is deterministic, so a failing sample is not retried, and a sample that fails some runs and passes others is a failure
- A **cell** passes iff it holds at least the section 2 minimums of distinct samples, all passing, recorded within 90 days
- A **batch** passes iff its reconciliation record meets the O2 rows of section 5, or is marked not reconcilable for one of the reasons listed there with the reviewer's price evidence
- **Gate 4** passes iff, in one run of `cargo test --profile release-fast --test test_suite` with `LITELLM_TEST_MODE=release`: every cell, batch, bridge row, gateway error row, and routing pattern passes; the actual sample count is at least `N_min`; no outbound request is unmatched and no recorded exchange is unused; the section 8 rehearsal has passed on the same tip SHA; and the release report records, besides the §11 fields, `N_min`, the actual count, each failure, and each waiver id. Any other result makes the entry return non-zero and defers cut-over (§13). Thresholds are not lowered after a run; changing one requires a superseding ADR before the next run

### 7. Waiver process **[设计方决定]**

A deviation that is not a defect to fix can be waived only by mapping it to one of two anchors:

- **(a) an appendix A row recorded `不适用（附理由）`**: the capability is not offered, so its samples leave the gate. The row's reason is the waiver reason
- **(b) a design entry that already declares the difference**: a §7.5.3 lossy row marked `drop` or `reject`, a §8.4.1 rejected parameter, a §8.18.3 settlement rule, a `差异` note in appendix A.3, or another numbered section or table row. The affected appendix A row keeps `已验收` and gets a note naming the waiver id, which is how §13's "record the reason in the matrix" is met

There is no third anchor. "Provider flaky", "fix later", a threshold override, and a deviation no design entry explains are not waivable; they are fixed, or the design is changed first and the waiver then cites the new entry

Each waiver is a record in the batch manifest: id, sample ids, fields, observed and expected values, root cause with evidence, anchor (A row id or design section and row), proposer, approver, and the `expect.toml` hash it applies to. The proposer is the owner of the capability; the approver is the project owner (the user) or a delegate the user names in writing in the release report, and is never the proposer. `xtask parity` checks that every waiver's anchor exists and, for (a), that the row is `不适用`. A waiver dies when its sample is re-recorded or its expectation changes, and must be approved again

An approved change of expectation (a golden update) follows the same rule: it is allowed only when the gateway's behavior changes deliberately, it cites the design entry that motivates the change, and it has a reviewer other than its author

### 8. Staging rehearsal of stateful families

The stateful families listed in section 2 are accepted by a rehearsal in staging with real providers, run in `record` mode so that every exchange is kept. For each `(stateful family, provider that natively declares it)`, at least one complete lifecycle runs: create, use, query, continue or poll, cancel, delete or expire, plus the failure steps of the §11 table for that family. Because live output is not deterministic, the rehearsal compares F1 to F4, F5 without the content values, F6 against the usage the provider reported in the same captured exchange, F7 as exact `Σ lines` over that usage, F8 against the basis §8.18.3 assigns, F9 (a), (c), (d), (e), (f), and the terminal states of the §8.18.6 and §8.15 state machines. The same pass/fail and waiver rules apply. Single-call exchanges captured by the rehearsal may join the replay set after review

## Alternatives Considered

**Diff against the old Python system run outside the repository**. It would need Python to run as part of acceptance (§2.4), and the project promises capability parity, not the old payloads, so every intended difference would need a waiver

**Byte-level golden comparison**. It fails on every gateway id, timestamp, and chunk boundary, and freezes wire details nobody depends on

**Expectations computed by an independent cost and usage implementation in test code**. A second implementation of normalization and pricing is the "same capability, two implementations" anti-goal of §2.3, and drifts from the domain code. Reviewed expectations plus sum identities plus provider reconciliation give independence without a second engine

**Tolerance bands on per-request cost (for example 1%)**. With `Decimal`, a pinned clock, and pinned prices the computation is exact, so a band only hides defects; tolerance belongs where the truth is measured by someone else (O2)

**Fill error and overload cells with synthesized 429/5xx bodies**. Forbidden by the no-mock-data rule and §11; those paths are covered by fault injection and by opportunistic real captures

## Consequences

Benefits:

- The gate is runnable without the old system and without any production data, and every threshold is a formula over recorded data
- A catalog price or mapping error that the reviewer and the code share is caught by provider reconciliation, not only by review
- Every waiver points at a decision someone already reviewed, so the gate can't be passed by declaring deviations acceptable

Costs:

- Recording is paid for with real spend across about 215 providers, and fresh within 90 days at cut-over; required error samples add little cost, long-input and tier samples add more
- O1 starts from the gateway's own first replay, so its correctness rests on human review, the sum identities, and O2; providers without a usage export rely on review alone
- 429, 529, and 5xx paths may have no replay sample if they were never observed while recording; their acceptance rests on §11 fault injection
- Randomized routing strategies are not covered by replay, only by domain tests
- Adds `LITELLM_TEST_MODE=record`, a third mode not named in §11, and a replay fixture layout under `tests/test_suite/fixtures/replay/`; the design should list both when this ADR is integrated
- Appendix A.1 has one row per provider, not per endpoint family, so anchor (a) can only waive a whole provider; waiving a single family of a provider needs anchor (b) or a finer appendix row
- §13 says a deviation may pass if its reason is recorded "in the matrix"; this ADR reads that as anchor (a) or anchor (b) plus a note on the affected row, which is narrower than a free-text reason
- `xtask parity` (planned) gains the waiver anchor check
