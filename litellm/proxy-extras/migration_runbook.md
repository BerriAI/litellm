# Database Migration Runbook

This is a runbook for creating and running database migrations for the LiteLLM proxy. For use for litellm engineers only.

> **AI AGENTS / ASSISTANTS:** If the script refuses with either a "STALE BRANCH" or "DESTRUCTIVE MIGRATION DETECTED" error, **do NOT** bypass it on your own (no `git rebase`, no `--skip-freshness-check`, no `--allow-destructive`). Surface the error to the human operator and wait for their explicit confirmation. See the [Branch freshness](#branch-freshness-check) and [Destructive migrations](#destructive-migrations-drop-column--drop-table) sections below.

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

## Destructive Migrations

A normal migration runs at startup, while pods of the previous release are still serving. That is safe for a change that only adds things. A change that removes or tightens something the previous release still uses (dropping a column, a table or an index, or swapping a unique key) breaks those pods if it runs at startup. Write that change as a destructive migration.

To write one, add a SQL file at `litellm_proxy_extras/destructive_migrations/<timestamp>_<name>.sql`. It is one plain SQL file, with no folder around it, and it needs no Python. Name the file with the current UTC time as `YYYYMMDDHHMMSS`, later than every existing migration and destructive migration. Each worker reports the newest migration name its build ships, picked by that date, so the new file is what makes this release differ from the previous one.

```sql
-- litellm_proxy_extras/destructive_migrations/20270101000000_drop_old_column.sql
ALTER TABLE "LiteLLM_Example" DROP COLUMN IF EXISTS "old_column";
```

The proxy runs the file once, after every live worker has reported the same newest migration for an hour, and records its name in `LiteLLM_DestructiveMigration`. Files run in name order, one at a time, in one transaction each, under a lock so only one worker runs it. A file that fails is rolled back, is not recorded and is retried an hour later.

Rules for the file:

- It runs on every database, including new installs and ones upgraded from any older release, so guard each statement with `IF EXISTS` or `IF NOT EXISTS`
- Keep to catalog-only statements such as `DROP COLUMN`, `DROP TABLE` and `DROP INDEX`. Anything that rewrites or scans a table holds its lock for as long as that takes, so measure it on a large table first
- Do not use `CREATE INDEX CONCURRENTLY` or anything else that cannot run inside a transaction
- Never backport a destructive migration to a release branch. Workers tell builds apart by the newest migration date, and a backported file would carry a date newer than migrations that branch does not have
- Never edit or rename a file after it has shipped, because databases that already ran it will not run it again
- The release that ships the file must still read and write correctly before it runs, since that is the state for at least an hour after the upgrade
- Leave the dropped column or table out of `schema.prisma` in the same release, and add what the release needs in a normal migration

## Rules

- Sync all `schema.prisma` files first (Step 0)
- Update `litellm/schema.prisma` first, then sync copies
- Review generated SQL before committing
- Use descriptive migration names
- Never edit existing migration files
- Commit schema + migration together

## Upgrade Impact Report

Migrations in this package are invisible to an operator reading a release: the notes list commit
titles, and the first pod to boot applies the migrations with `prisma migrate deploy` while the
pods running the previous version are still serving traffic. `litellm/scripts/ci_cd/migration_impact.py` diffs the
migration set between two refs and rates every statement by what it does to those older pods:

| Severity | Meaning |
|---|---|
| `breaking` | The old pods cannot recover on their own. A column their client selects is dropped, renamed or changed to a type it cannot read, or a NOT NULL now rejects the rows they write |
| `write-reject` | A new constraint (foreign key, check, unique) on columns the old pods write. Rows they write that violate it are rejected; whether any do depends on the data |
| `prepared-plan` | The result type of a query the old pods have prepared changes: a whole-row `SELECT <alias>.*` gains a column, or a column widens. The plans cached on their pooled connections are rejected with `cached plan must not change result type` until those connections are recreated ([#36418](https://github.com/BerriAI/litellm/issues/36418)) |
| `lock` | The migration takes a blocking lock, or rewrites rows, on a table already serving traffic. This includes foreign keys from new tables to existing tables the old pods use |
| `unrated` | The report has no rule for the statement, such as a trigger change or `DROP CONSTRAINT`. Read it by hand |
| `info` | No effect on the old pods: changes confined to new tables, and columns the old pods do not know |

The evidence is the base version itself, not a hardcoded list. `schema.prisma` at `--base` says
which columns the old Prisma client selects and writes, so dropping a column that schema never
declared is `info`, and dropping one it does declare is `breaking`. The source tree at `--base`
holds the raw `SELECT <alias>.*` queries whose plans go stale. The report's footnote names both.

The report reads SQL written as string literals in Python under `litellm/` and `enterprise/`. It
does not see a query assembled from variables or one in Rust code, so a whole-row read written
that way is not rated. It rates table, column, index, constraint, type, and view statements, plus
`TRUNCATE` and `DELETE`. Anything else that could change what the old pods see is `unrated`. Files
under `destructive_migrations/` are not in the report, because the proxy runs them only after every
worker is on the new version.

Manually dispatch `migration-impact.yml` to add the report to the workflow summary. Reports are
not added to release bodies automatically. To see it for
any pair of versions yourself:

```bash
python3 litellm/scripts/ci_cd/migration_impact.py --base v1.93.0 --head v1.99.0
python3 litellm/scripts/ci_cd/migration_impact.py --base v1.93.0 --head v1.99.0 --format json
```

Standard library only, so it needs no `uv sync`. `--fail-on breaking` exits non-zero when a
migration in the range is not safe to apply under a rolling upgrade; `--fail-on write-reject`
also stops on constraints the old pods might violate.

---

**Done with migration?** See [build_and_publish.md](./build_and_publish.md) to publish a new `litellm-proxy-extras` package.
