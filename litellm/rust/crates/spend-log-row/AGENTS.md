# spend-log-row

This crate owns the formats one billed request is stored in. It decides every column and key, and nothing else does

- `row` builds the `LiteLLM_SpendLogs` row (`SpendLogRow`)
- `accounting` builds what the ledger stores with it: `row.ledger_columns(LedgerInput)`
- `legacy` builds what the legacy spend writer's queues hold: `row.legacy_charge(LegacyInput)`, with the balance targets, the daily row, and its key for each daily table

Rules

- One builder per format. `DailyRow::new(DailyRequest, DailyPricing)` is the only place a daily row is built. The Python writer reaches it through `python-bridge`, and a written row reaches it through `legacy_charge`. Never build a `DailyRow` field by field in another crate or in Python
- A host passes in what only it can price (`DailyPricing`: endpoint, savings, guardrail share, customer margin). Everything that follows from the request itself (the date, cache tokens, request counts, timing) is derived here
- Unknown input is refused, never dropped. The input types deny unknown fields, and an entity or table with no variant is an error at the caller
- This crate does no I/O and holds no queue. It never depends on `spend-log-writer`, `callbacks-spend-log`, `config`, or a Redis or database crate
- A new balance entity or daily table is added here first, as a variant. `tests/unit/proxy/db/db_transaction_queue/test_spend_update_queue.py` runs every Python `Litellm_EntityType` through `BalanceEntity`
