# callbacks-spend-log

This crate is the spend log callback: on a finished call it gathers what the hooks and the host know, asks `spend-log-row` for the row and its ledger columns, and queues the result in `spend-log-writer`

Rules

- Gather inputs only. The row and the ledger columns are built by `spend-log-row` (`SpendLogRowBuilder`, `row.ledger_columns`)
- The callback never reads config. A host that cannot settle a request through the ledger does not serve it, so the callback has no legacy branch
- It queues and returns. Flushing and parking belong to the writer and to the host that wires the callback
- What needs host state (accounting windows, savings, customer entities, alerts) goes through a `host` call, kept as small as possible
