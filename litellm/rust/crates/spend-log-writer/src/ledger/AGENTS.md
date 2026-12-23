# Writing spend logs with their charges

- Each request writes one spend log row and one charge, in one Postgres transaction
- `Charges::Applied` is what the Rust gateway uses unless `use_spend_logs_ledger` is `true`. The charge is added to the balances, the daily tables, and the budget windows in the transaction that writes the row, and no `LiteLLM_SpendLogDelivery` row is stored. A request whose own log was already stored is not charged again, so a replayed pass charges a logged request once. A caller sees its `request_id`, so a different row stored under that id never cancels the charge: the log then goes in under the charge's delivery id, which the server makes, and a replay finds it there
- An applied charge waits on a row another writer holds for `SPEND_ROLLUP_LOCK_TIMEOUT_MS`, as the Python rollups do
- A charge with no log kept (`disable_spend_logs`) has no row to find on a replay, so a pass whose commit was lost charges it again. The Python proxy's own queues retry a failed balance update the same way. Only the ledger's delivery row made such a charge exactly once
- `Charges::Delivered` is the spend logs ledger, which `use_spend_logs_ledger: true` asks for. The charge is stored as a pending delivery, and the Python accounting worker applies it later. The Python proxy's own writer uses it too
- This module queues rows and delivers them to Postgres. It hands a failed write back to its caller. Only a failed ledger pass may be parked in Redis, since a Python pod can write a delivery and cannot apply a charge the gateway holds
- Row formats and the projection of a charge are built in `spend-log-row`. The statements that apply a charge are in `repositories`. This module only delivers them
- What it writes must match what the Python host writes: the delivery in ledger mode, and the same rows `apply_deliveries` in `litellm/accounting/application.py` writes otherwise
