SELECT COUNT(*) AS "count!" FROM (SELECT 1 FROM "LiteLLM_ClaudeCodePluginVersion" WHERE plugin_id = $1 LIMIT 1) AS history
