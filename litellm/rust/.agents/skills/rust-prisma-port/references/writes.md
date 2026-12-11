# Writes

A Prisma write in Python was often several calls with Python logic between them. Ported one call at a time, it keeps every race the Python version had and adds new ones, because the Rust side no longer shares Python's locks unless it takes them. Port the whole operation as one transaction

## One operation, one transaction

- A write of more than one statement runs in `Database::transaction` inside `Database::run`. It rolls back unless the steps return `Ok`, so the stale-plan retry starts from nothing
- Each step takes `&mut impl Connections`, so the database test runs the same steps on one uncommitted transaction through `OneTransaction`
- Stamp `created_at` and `updated_at` and generate ids in the statement. See [what Prisma did for you](prisma-semantics.md)
- A sub-millisecond `lock_timeout` rounds to `0ms`, which Postgres reads as no timeout. Timeouts cross the API as whole non-zero milliseconds (#51549)

## Locks, in Python's order

The Python management endpoints keep writing the same rows through Prisma. A Rust write that skips their lock loses updates, and one that takes locks in another order can deadlock against them

- Team roster writes take `pg_advisory_xact_lock(hashtext(team_id))` first, the key Python's `TEAM_ADVISORY_LOCK_SQL` uses, then read the roster, then lock the user row `FOR UPDATE` (#52766, #54845)
- The team insert goes insert, advisory lock, team row `FOR UPDATE`, then the access groups `ORDER BY access_group_id COLLATE "C" FOR UPDATE` (#54846)
- A batch upsert locks rows in the order Python sorted them. `UNNEST ... WITH ORDINALITY ... ORDER BY position` keeps it (#53704)
- Rows no lock covers need one statement. Key creation takes no team lock, so archiving a member's keys and deleting them as two statements deleted a key created in between with no archive row. `archive_and_delete_member_keys.sql` is one `DELETE ... RETURNING` feeding the archive `INSERT` (#54825)

## Check before the first write

- Everything that can refuse the operation runs before anything is written. A roster entry the host's model refused failed after the removal had committed, and the deleted key hashes were lost. The caller's `accepts(&RawJson)` check now runs under the lock, before any write (#54825)
- A check Python made as a separate read before its insert moves into the insert's own condition, as the email uniqueness test in `insert_user.sql` did. Two sign-ins could both pass the separate read (#52756)
- A host that may still hand the request to Python uses a read that writes nothing. `UserRepository::find` exists beside `resolve` for that (#54868)

## Racing inserts

- An insert another writer can beat is `ON CONFLICT DO NOTHING` returning `Inserted::Created` or `Inserted::Conflict`
- Read the winner in a second statement. One statement sees one snapshot, so an insert with a fallback `SELECT` in the same statement returns nothing for the row that beat it. The first email backfill did exactly that (#54823)
- To hand back an existing row untouched from the same statement, `insert_team_membership.sql` uses `ON CONFLICT (user_id, team_id) DO UPDATE SET user_id = EXCLUDED.user_id` with `RETURNING` (#52766)
- A conflict target is a contract with the schema. A migration that changes the unique key under an `ON CONFLICT (cols)` fails every write from pods still on the old version with `42P10` during a rolling upgrade (#57584)

## What a write returns

- The stored row, from the same statement with `RETURNING`, in the exact projection that object's read uses, `COALESCE` and `RawJson` aliases included. The host caches that row and never patches a copy. The price is that every write repeats the read's column list, so a new column touches each of them
- State read after the write, for anything the host publishes. An audit log and a gauge fed from a roster read before the lock recorded eleven different sizes across twenty-four concurrent joins. The append's own `RETURNING members_with_roles` feeds both now (#52766)
- The facts the host evicts and audits by: the roster before and after, the deleted key hashes, the JWT claims mapped to them, and the access group ids a reconcile touched. The repository touches no cache

## JSON and array columns

- Append to a JSON array in SQL, so entries stored in an older shape stay as they are: `CASE WHEN jsonb_typeof(col) = 'array' THEN col ELSE '[]'::jsonb END || jsonb_build_array(...)` (#52766)
- `array_append(COALESCE(col, '{}'), $2)` guarded by `NOT ($2 = ANY(COALESCE(col, '{}')))`, so a repeat is a no-op (#52766)
- A batch is one `INSERT ... SELECT FROM jsonb_to_recordset($1)`, stored whole or not at all (#52779)
- Copying a row into an archive table lists every column by hand and wraps each array in `COALESCE(col, '{}')`. A new column on the source table has to be added to both lists (#54845, #57543)

## Deadlines

- One read's deadline covers one read. A permission read nested inside the key read's deadline rejected valid keys when the permission table was slow, and so did a cache write inside the database deadline (#53325)
- How a failed nested read degrades is decided in `auth-store`: dropped on a replica read, failed on a writer read
