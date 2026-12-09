SET LOCAL lock_timeout = '10s';

ALTER TABLE "LiteLLM_UserTable" ADD COLUMN IF NOT EXISTS "chat_owner_id" UUID;
ALTER TABLE "LiteLLM_UserTable" ALTER COLUMN "chat_owner_id" SET DEFAULT gen_random_uuid();
