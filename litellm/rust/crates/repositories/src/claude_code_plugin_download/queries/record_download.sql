INSERT INTO "LiteLLM_ClaudeCodePluginDownload" AS r ("plugin_id", "version", "digest", "authenticated", "user_id", "user_email", "key_alias", "team_id", "team_alias")
SELECT v."plugin_id",
        v."version",
        v."digest",
        v."authenticated",
        v."user_id",
        v."user_email",
        v."key_alias",
        v."team_id",
        v."team_alias"
FROM jsonb_populate_record(NULL::"LiteLLM_ClaudeCodePluginDownload", $1::jsonb) AS v
