# Ledger accounting

- Ledger is the default accounting mode. Each request writes one spend log row, and balances and the daily tables are derived from those rows later.
- `use_spend_logs_ledger` in config.yaml picks the mode for the Python proxy's own requests: only `true` puts them on the ledger. A request the Rust gateway serves is on the ledger whatever the flag says.
- Legacy accounting stays in Python and will not be ported to Rust. A config that asks for it is served by Python.
- This module queues ledger rows and delivers them to Postgres. It hands a failed write back to its caller, which parks it in Redis when the Redis transaction buffer is on.
- Row formats are built elsewhere. This module only delivers them.
- What it writes must match what the Python host writes in ledger mode.
