# ADR 002: Budget periods are calendar-aligned period IDs, with no reset job

Status: Accepted

## Context

Design §14 ADR-003; design §6.1 and §8.2. Implemented in `crates/domain/src/limits/` (`period.rs`, `budget.rs`, `policy.rs`).

The Python system stores a spend counter on each entity and a `budget_reset_at` timestamp, and a periodic `reset_budget` job zeroes the counter when the timestamp passes. The reset time drifts with job timing, and an instance with a skewed clock can write a request that straddles midnight into either period. A hard budget is checked and reserved inside one PostgreSQL transaction (§8.2), so the period that transaction counts against has to be a value every instance agrees on

## Decision

A budget counts against a period ID derived from the period kind and a UTC calendar date, such as `2026-10` for `Month`. `BudgetPeriod` is `Day`, `Week` (ISO-8601 weeks, starting Monday), `Month`, or `Total`. The first request of a new period inserts a new `budget_accounts` row for that period ID, so nothing resets and no reset job exists. `Total` has a fixed `period_start` at the epoch (1970-01-01)

The period is taken from the PostgreSQL transaction time (`transaction_timestamp()`) of the admission transaction, never from an instance's local clock. It is fixed at root-request admission: a stream or retry that crosses a period boundary settles in the period it was admitted in, so a release and its charge never land in two periods

V1 supports UTC alignment only, not per-entity time zones. `LimitPolicy` validation is a pure domain function run when an admin writes the policy: `None` means unlimited, `hard_limit = 0` forbids calls, a negative limit is invalid, `soft_limit <= hard_limit`

## Alternatives Considered

**A reset job keyed on `budget_reset_at`**, as in Python. It needs leader election and a catch-up rule after downtime, and the counter is wrong between the boundary and the job's run

**Rolling windows for budgets**. Rolling windows suit rate limits, which stay in Redis (`rpm`, `tpm`, `tpd`). A budget is a financial account that finance reads per calendar period, and a rolling window cannot be settled or reconciled per period

**Per-entity time zones**. Deferred: it multiplies period IDs for one team and makes rollups across entities misalign

## Consequences

Benefits:

- No reset job, no reset drift, and a restart or outage cannot skip a reset
- All instances agree on the period because the database decides it

Costs:

- Account rows accumulate, one per entity, resource, and period, so old periods need the retention and rollup handling of the ledger
- A deployment that wants local-midnight budgets cannot have them in V1
