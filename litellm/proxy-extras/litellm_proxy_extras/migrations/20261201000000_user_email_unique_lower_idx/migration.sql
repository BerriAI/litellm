SET LOCAL lock_timeout = '10s';

-- CreateIndex
-- Turn user_email uniqueness into a database invariant, matched case-insensitively so
-- 'User@Example.com' and 'user@example.com' cannot coexist, and partial so any number
-- of users may still have no email at all. Closes the races in GitHub Issue #55453,
-- where concurrent user creation inserted two rows for one email because every check
-- before the insert was application-level.
-- Replaces LiteLLM_UserTable_user_email_lower_idx, whose job (fast case-insensitive
-- lookups for the duplicate-email pre-checks) the unique index does as well.
-- Skipped, with a warning, when the table already holds duplicate emails so such a
-- deployment still boots. Deduplicate them, then create
-- litellm_usertable_user_email_lower_key by hand to switch the constraint on.
DO $$
BEGIN
    CREATE UNIQUE INDEX "litellm_usertable_user_email_lower_key" ON "LiteLLM_UserTable"(LOWER("user_email")) WHERE "user_email" IS NOT NULL;
    DROP INDEX IF EXISTS "LiteLLM_UserTable_user_email_lower_idx";
EXCEPTION WHEN unique_violation THEN
    RAISE WARNING 'duplicate user_email rows present, unique index litellm_usertable_user_email_lower_key not created, LiteLLM_UserTable_user_email_lower_idx kept';
END
$$;
