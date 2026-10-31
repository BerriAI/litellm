# ADR 005: Settlement basis matrix; only Unknown enters uncertain

Status: Accepted

## Context

Design §14 ADR-023; design §8.7 and §8.7.1. Implemented in `crates/domain/src/billing/` (`operation.rs` for the state machine, `settlement.rs` for the basis and the partial-evidence rule, `roles.rs`).

Billing writes an operation before the upstream call and settles it after. A call can end without a complete usage report: a client cancels a stream, a connection drops after the first token, a provider answers 529, or the process dies after dispatch. If every such end is "uncertain" and waits for a person, the backlog grows with ordinary traffic, and if every such end settles at zero, the gateway loses real spend. Each end has to map to a known amount or to an explicit unknown

## Decision

Every settlement records a `settlement_basis`, a domain enum:

- `Authoritative`: the upstream returned complete usage, and the operation settles at that usage
- `ProvenZero`: an explicit HTTP error arrived before the commit point and the adapter's contract table declares that provider and error class as not billed, or dispatch failed before sending; settles at 0. An exact cache hit also settles as `ProvenZero`, via `cache_hit_settle` straight from `reserved`
- `ContractEstimated`: the meter is fixed by the request or contract (characters, queries, pages), or the protocol's usage source is `estimated`, and the call completed normally; settles at the contract measure or a tokenizer estimate with `usage_source = estimated`
- `PartialEvidence`: a canceled stream, a break after the commit point, or a `fail_closed` plugin abort, with some usage observed; settles at observed input plus forwarded output tokens times `safety_factor` (default 1.2, at least 1), and the evidence is stored. The factor multiplies only the forwarded output token count, the product is rounded up to a whole token, and the observed input is not multiplied
- `Unknown`: the process died after dispatch, or the connection broke with no response bytes, or the commit result is unknown; the operation goes to `uncertain` and keeps its reservation

Only `Unknown` produces `uncertain`. The transition table `(from, event) -> to` is a pure domain function tested for every combination, and all writes check the lease generation except `submit_evidence`, which checks the evidence, and `async_pending` writes, which check `async_jobs.poll_generation`

Three rules were settled during implementation. The `settlement_basis` column is nullable: a manual `resolve` into `settled` writes no basis, since none of the five values applies, and the verified amount and evidence go to `billing_resolutions`, while every other transition into `settled` must write one. An operation carries `settlement_contract` (`metered` or `price_contract`), written at `admit` and immutable, and recovery picks its transition from that column rather than re-deriving it, so a priced MCP tool call whose dispatch lease expired settles `Authoritative` from the price table instead of becoming uncertain. Manual `resolve` and `resolve_not_executed` take over the lease first (generation + 1) and write with the new generation, including an uncertain operation that came from `async_pending` with its lease fields cleared

## Alternatives Considered

**Treat every non-`Authoritative` end as uncertain**. Cancels and 5xx errors are common, so manual reconciliation would scale with traffic

**Settle unknown ends at zero**. A crash after dispatch would erase real upstream spend with no trace and break the hard-budget guarantee

**Settle unknown ends at the full reservation**. It overcharges every crash, and the reservation is an upper bound, not an estimate

**Derive the contract at recovery time**. The recovery task and the original worker could disagree, which strands priced tool calls in `uncertain`

## Consequences

Benefits:

- The manual queue holds only calls whose spend is truly unknown, and every settled amount names its evidence class
- The matrix and its transitions are testable without a database

Costs:

- Each adapter needs a contract table of which error classes are not billed, and a wrong entry mis-settles to zero
- The `safety_factor` is a configured guess for partial streams, so the settled amount can differ from the provider's bill
- Consumers of `settlement_basis` must treat a null value on a manually resolved operation as legitimate
