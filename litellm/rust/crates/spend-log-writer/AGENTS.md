# spend-log-writer

This crate carries queued requests and writes them to the ledger. It decides no column, key, or count

- `entry` holds one queued request (`QueuedSpendLog`): its row and its ledger charge
- `queue` bounds the queue by bytes
- `ledger` writes rows and pending deliveries to Postgres, with batching, poison-row isolation, retries, and requeue

Rules

- Formats come from `spend-log-row`. Do not add a row or payload type here, and do not read a row's metadata to derive one
- The ledger is the only accounting this crate serves. Legacy accounting stays in the Python proxy, so there is no legacy charge, mode enum, or second delivery path here
- Delivery to Redis is not here. Parking a failed write in the transaction buffer belongs to `redis-store` and to the host that wires the callback
- Whoever flushes decides when. This crate exposes one pass (`flush`) and a wake callback
