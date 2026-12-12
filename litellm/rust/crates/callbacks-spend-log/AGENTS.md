# callbacks-spend-log

This crate is the spend log callback: on a finished call it gathers what the hooks and the host know, asks `spend-log-row` for the row and its charge, and queues the result in `spend-log-writer`

Rules

- Gather inputs only. The row, the ledger columns, and the legacy charge are built by `spend-log-row` (`SpendLogRowBuilder`, `row.ledger_columns`, `row.legacy_charge`). Do not build a daily row, a key, or cache token counts here
- The callback is told how to settle rows with `settling_by(AccountingKind)`. It never reads config, and it never chooses between ledger and legacy itself
- It queues and returns. Flushing, parking, and publishing belong to the writer and to the host that wires the callback
- What needs host state (accounting windows, savings, customer entities, alerts) goes through a `host` call, kept as small as possible
