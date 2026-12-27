UPDATE "LiteLLM_ClaudeCodePluginTable"
SET "anonymous_download_count" = "anonymous_download_count" + 1
WHERE "id" = $1
