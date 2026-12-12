SET LOCAL lock_timeout = '10s';

CREATE TABLE IF NOT EXISTS "LiteLLM_ChatUIConversation" (
    "id" TEXT NOT NULL,
    "owner" TEXT NOT NULL,
    "title" TEXT NOT NULL,
    "default_model" TEXT,
    "a2a_agent_id" TEXT,
    "pinned" BOOLEAN NOT NULL DEFAULT FALSE,
    "archived" BOOLEAN NOT NULL DEFAULT FALSE,
    "revision" INTEGER NOT NULL DEFAULT 0,
    "a2a_context_id" TEXT,
    "a2a_task_id" TEXT,
    "active" JSONB,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updated_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "LiteLLM_ChatUIConversation_pkey" PRIMARY KEY ("id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_ChatUIConversation_owner_id_idx" ON "LiteLLM_ChatUIConversation" ("owner", "id");

CREATE TABLE IF NOT EXISTS "LiteLLM_ChatUIMessage" (
    "conversation_id" TEXT NOT NULL,
    "seq" INTEGER NOT NULL,
    "id" TEXT NOT NULL,
    "role" TEXT NOT NULL,
    "parts" JSONB NOT NULL,
    "model" JSONB,
    "a2a_agent_id" TEXT,
    "status" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "LiteLLM_ChatUIMessage_pkey" PRIMARY KEY ("conversation_id", "seq"),
    CONSTRAINT "LiteLLM_ChatUIMessage_conversation_id_fkey" FOREIGN KEY ("conversation_id")
        REFERENCES "LiteLLM_ChatUIConversation" ("id") ON DELETE CASCADE ON UPDATE CASCADE
);
