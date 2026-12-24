# spend-log-row

This crate owns the formats one billed request is stored in. It decides every column and key, and nothing else does

- `row` builds the `LiteLLM_SpendLogs` row (`SpendLogRow`)
- `accounting` builds what the ledger stores with it: `row.ledger_columns(LedgerInput)`

Rules

- One builder per format. Never build a row or a ledger column field by field in another crate or in Python
- A host passes in what only it can price. Everything that follows from the request itself is derived here
- Unknown input is refused, never dropped
- This crate does no I/O and holds no queue. It never depends on `spend-log-writer`, `callbacks-spend-log`, `config`, or a Redis or database crate
- Legacy spend accounting is not ported to Rust. The Python proxy builds its balance updates and daily rows for the requests it serves with `use_spend_logs_ledger` unset or `false`; a request the gateway serves stores a delivery either way. Do not add a legacy balance, daily row, or key type here
