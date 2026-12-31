SET LOCAL lock_timeout = '10s';

-- No default, so Postgres 10 adds it without rewriting the table.
ALTER TABLE "LiteLLM_VerificationToken" ADD COLUMN IF NOT EXISTS "role_ids" TEXT[];
