# spend-log-row

This crate owns the formats one billed request is stored in. It decides every column and key, and nothing else does

- `row` builds the `LiteLLM_SpendLogs` row (`SpendLogRow`)
- `accounting` builds the accounting payload stored or applied with it: `row.ledger_columns(LedgerInput)`
- `charge` turns that payload into the rows it is charged to: `project(payload)` gives one `Contribution` per row, and `totals` sums several requests into one per row

Rules

- One builder per format. Never build a row or a ledger column field by field in another crate or in Python
- A host passes in what only it can price. Everything that follows from the request itself is derived here
- Unknown input is refused, never dropped
- This crate does no I/O and holds no queue. It never depends on `spend-log-writer`, `callbacks-spend-log`, `config`, or a Redis or database crate
- `charge` is the only Rust copy of `litellm/accounting/projection.py`, and it must give what Python gives for the same payload. `tests/goldens/charges.json` pins it, recorded by `scripts/record_charge_goldens.py`. A change to the Python projection reruns the recorder and updates `charge` in the same PR
- A table a request can be charged to is a `ChargedTable` variant. `repositories` matches on it to pick the statement, so a new table does not compile until it is applied
