# Database Migration Runbook

This is a runbook for creating and running database migrations for the LiteLLM proxy. For use for litellm engineers only.

> **AI AGENTS / ASSISTANTS:** If the script refuses with either a "STALE BRANCH" or "DESTRUCTIVE MIGRATION DETECTED" error, **do NOT** bypass it on your own (no `git rebase`, no `--skip-freshness-check`, no `--allow-destructive`). Surface the error to the human operator and wait for their explicit confirmation. See the [Branch freshness](#branch-freshness-check) and [Destructive migrations](#destructive-migrations-drop-column--drop-table) sections below.

The proxy and migration job apply the packaged `migrations/*/migration.sql` files in directory-name order through the shared Rust migration engine. Python calls `deploy` through the PyO3 extension shipped in `litellm-proxy-extras`. A Rust host can call `litellm_db_migrate::deploy` directly with the same resolved PostgreSQL URL, schema and migration directory, and the timeouts `Timeouts::from_env` reads. They share the PostgreSQL advisory lock and `_prisma_migrations` ledger with Prisma, so an upgrade continues from existing history. Set `DIRECT_URL` to the writer when using a transaction pooler. The `schema` parameter on `DATABASE_URL` selects the target schema.

The shared [migration policy](../rust/crates/db-migrate/src/policy.rs) reads the [released checksums and concurrent index definitions](../rust/crates/db-migrate/data). A migration's identity is its full directory name.

| What the runner finds | What happens |
| --- | --- |
| A bundled name is missing from finished history | Apply it, even if it sorts before a finished migration or shares its timestamp. |
| A finished name has a different checksum | Accept line-ending differences and published variants of the same file. Otherwise stop before applying pending SQL and preserve the ledger for investigation. |
| An older binary sees an active name it does not ship | Skip legacy schema reconciliation so a backport cannot drop newer objects. The historical `0_init` baseline is recognized. |
| A declared concurrent index migration was interrupted | The retry checks the expected table and index and repairs an invalid index before recording completion. Custom SQL with an uncertain commit requires operator verification. |

[released_migration_checksums.txt](../rust/crates/db-migrate/data/released_migration_checksums.txt) lists names with multiple SQL variants in the published `litellm-proxy-extras` packages through 0.4.123. Each tab-separated line contains a full name followed by the SHA-256 digests of the released files. New changes should ship in a new migration directory.

With Prisma-style TLS URLs, `sslaccept=strict` verifies the server certificate and hostname. For mutual TLS, `sslidentity` selects the PKCS#12 client identity and `sslpassword` unlocks it. A relative identity path resolves beside `schema.prisma`. An image with a read-only root needs a writable temporary directory for the operation's certificate and encrypted private key.

The migration engine connects with SQLx. A setting it cannot enforce, such as `channel_binding=require`, `require_auth`, `gssencmode=require`, `target_session_attrs`, `service` or a libpq host list, stops the migration before it connects.

Prisma still provides schema diffs for migration authoring. LiteLLM no longer pushes the schema, repairs drift, or baselines a database on its own: a database with tables but no migration history must be baselined by recording each shipped migration as applied.

## Step 0: Sync All `schema.prisma` Files

Before doing anything else, make sure all `schema.prisma` files in the repo are in sync. There are multiple copies that must match:

| File | Purpose |
|------|---------|
| `litellm/schema.prisma` (canonical) | Source of truth |
| `litellm/proxy/schema.prisma` | Used by the proxy server |
| `litellm/proxy-extras/litellm_proxy_extras/schema.prisma` | Used for migration generation |

**Sync process:**

```bash
# 1. Diff all schema files against the root source of truth
diff litellm/schema.prisma litellm/proxy/schema.prisma
diff litellm/schema.prisma litellm/proxy-extras/litellm_proxy_extras/schema.prisma

# 2. If there are differences, copy the root schema to all locations
cp litellm/schema.prisma litellm/proxy/schema.prisma
cp litellm/schema.prisma litellm/proxy-extras/litellm_proxy_extras/schema.prisma

# 3. Verify all files are now identical
diff litellm/schema.prisma litellm/proxy/schema.prisma && echo "proxy schema in sync" || echo "MISMATCH"
diff litellm/schema.prisma litellm/proxy-extras/litellm_proxy_extras/schema.prisma && echo "extras schema in sync" || echo "MISMATCH"
```

> **Do NOT proceed to migration generation until all schema files are identical.**

## Step 1: Quick Start — Generate Migration

```bash
# Install deps for this command
uv sync --frozen --all-groups --all-extras
brew install postgresql@14  # macOS

# Add to PATH
export PATH="/opt/homebrew/opt/postgresql@14/bin:$PATH"

# Run migration
uv run --with testing.postgresql python litellm/scripts/ci_cd/run_migration.py "your_migration_name"
```

## What It Does

1. **Verifies the current branch is up to date with origin's current default branch** (see [Branch freshness](#branch-freshness-check))
2. Creates temp PostgreSQL DB
3. Applies existing migrations
4. Compares with `schema.prisma`
5. Generates new migration if changes found
6. **Refuses to write if the generated SQL contains `DROP COLUMN`, `DROP TABLE`, or `DROP INDEX`**, unless `--allow-destructive` is passed

## Branch Freshness Check

Before generating anything, `run_migration.py` runs `git fetch origin <base>` and refuses to proceed if `HEAD` is behind `origin/<base>`. The default base is discovered from origin's advertised HEAD on each run, so an existing clone follows a default-branch change without trusting cached `origin/HEAD`. If discovery or fetching fails, migration generation stops. A previous incident saw a stale branch silently drop production columns; freshness is the first-line defense.

Flags:

- `--base-branch <name>` — check against a different base (e.g. a release branch). Defaults to origin's current default branch
- `--skip-freshness-check` — bypass entirely. Only for intentional migrations against an older base.

When the guard fires:

1. Update your branch:

   ```bash
   base_branch=$(python3 litellm/scripts/default_branch.py --branch) &&
     git fetch origin "+refs/heads/$base_branch:refs/remotes/origin/$base_branch" &&
     git rebase "origin/$base_branch"
   ```
2. Re-run `run_migration.py`.

> **AI AGENTS / ASSISTANTS:** Do **not** auto-rebase or auto-pass `--skip-freshness-check`. A bad conflict resolution during rebase can itself drop the human's in-progress schema edits. Surface the error and wait for explicit confirmation.

## Destructive Migrations (DROP COLUMN / DROP TABLE / DROP INDEX)

If the generated diff contains `DROP COLUMN`, `DROP TABLE`, or `DROP INDEX`, `run_migration.py` exits non-zero and refuses to write the migration file. A previous incident saw newly-added columns silently dropped by a stale branch and merged to main — this guard exists to prevent a repeat.

When the guard fires:

1. Run `git fetch origin && git status` — confirm your branch is up to date with the base branch.
2. Re-check all `schema.prisma` files are in sync (Step 0).
3. Review EACH `DROP` statement printed in the error — is it actually intended?
4. Only if the drops are genuinely intentional, re-run with the flag:

   ```bash
   uv run --with testing.postgresql python litellm/scripts/ci_cd/run_migration.py "your_migration_name" --allow-destructive
   ```

> **AI AGENTS / ASSISTANTS:** Do **not** automatically re-run the command with `--allow-destructive`. If the guard fires while you are driving the runbook for a human, stop, show them the error, and wait for their explicit confirmation before passing the flag. Auto-passing `--allow-destructive` is the exact failure mode this guard exists to prevent.

## Common Fixes

**Missing testing module:**
```bash
uv run --with testing.postgresql python litellm/scripts/ci_cd/run_migration.py "your_migration_name"
```

**initdb not found:**
```bash
brew install postgresql@14
export PATH="/opt/homebrew/opt/postgresql@14/bin:$PATH"
```

**Empty migration directory error:**
```bash
rm -rf litellm/proxy-extras/litellm_proxy_extras/migrations/[empty_dir]
```

## Rules

- Sync all `schema.prisma` files first (Step 0)
- Update `litellm/schema.prisma` first, then sync copies
- Review generated SQL before committing
- Use descriptive migration names
- Never edit existing migration files
- Commit schema + migration together

---

**Done with migration?** See [build_and_publish.md](./build_and_publish.md) to publish a new `litellm-proxy-extras` package.
