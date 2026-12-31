SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_Role" (
    "role_id" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "description" TEXT NOT NULL DEFAULT '',
    "permissions" TEXT[] DEFAULT ARRAY[]::TEXT[],
    "version" INTEGER NOT NULL DEFAULT 1,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "created_by" TEXT NOT NULL,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_by" TEXT NOT NULL,
    CONSTRAINT "LiteLLM_Role_pkey" PRIMARY KEY ("role_id")
);

CREATE UNIQUE INDEX IF NOT EXISTS "LiteLLM_Role_name_key" ON "LiteLLM_Role"("name");

CREATE TABLE IF NOT EXISTS "LiteLLM_RoleAssignment" (
    "user_id" TEXT NOT NULL REFERENCES "LiteLLM_UserTable"("user_id") ON DELETE CASCADE ON UPDATE CASCADE,
    "role_id" TEXT NOT NULL,
    "assigned_by" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "LiteLLM_RoleAssignment_pkey" PRIMARY KEY ("user_id", "role_id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_RoleAssignment_role_id_idx" ON "LiteLLM_RoleAssignment"("role_id");
