# spend-log-writer

This crate carries queued requests and writes them. It decides no column, key, or count

- `entry` holds one queued request (`QueuedSpendLog`): its row, its ledger charge, and its `Accounting`, which says whether the ledger settles it or it carries a `LegacyCharge` for a producer that delivers to the legacy writer's queues
- `queue` bounds the queue by bytes
- `ledger` writes rows and pending deliveries to Postgres, with batching, poison-row isolation, retries, and requeue

Rules

- Formats come from `spend-log-row`. Do not add a row, payload, daily row, or key type here, and do not read a row's metadata to derive one
- `Accounting` is the one type for how a request is settled. A producer told which one to queue takes the derived `AccountingKind`. Do not add a second mode enum or an `Option` beside it
- Delivery to Redis is not here. Parking and publishing to the transaction buffer belong to `redis-store` and to the gateway's spend log callback wiring
- Whoever flushes decides when. This crate exposes one pass (`flush`) and a wake callback
