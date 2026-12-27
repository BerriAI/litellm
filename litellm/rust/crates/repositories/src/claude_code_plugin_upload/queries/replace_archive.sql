INSERT INTO "LiteLLM_ClaudeCodePluginUpload" ("plugin_name", "content") VALUES ($1, $2)
ON CONFLICT ("plugin_name") DO UPDATE SET "content" = EXCLUDED."content"
