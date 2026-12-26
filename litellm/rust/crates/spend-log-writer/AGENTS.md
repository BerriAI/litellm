# spend-log-writer

This crate carries queued requests and writes them to Postgres with their charges. It decides no column, key, or count

- `entry` holds one queued request (`QueuedSpendLog`): its row and its ledger charge
- `queue` bounds the queue by bytes
- `ledger` writes rows to Postgres with their charges, with batching, poison-row isolation, retries, and requeue. `Charges` says what becomes of a charge. `Applied` writes it to the spend tables in the transaction that writes the row, and `Delivered` stores it as a pending delivery for the Python accounting worker

Rules

- Formats come from `spend-log-row`. Do not add a row or payload type here, and do not read a row's metadata to derive one
- A charge is projected by `spend-log-row` and applied by `repositories`. This crate only picks between the two `Charges` its host asked for, so there is no balance, daily row, or SQL here
- Delivery to Redis is not here. Parking a failed write in the transaction buffer belongs to `redis-store` and to the host that wires the callback
- Whoever flushes decides when. This crate exposes one pass (`flush`) and a wake callback
