INSERT INTO "LiteLLM_ClaudeCodePluginVersion" AS r ("plugin_id", "version", "description", "manifest_json", "published_at", "published_by", "archive_available", "id", "content")
SELECT v."plugin_id",
        v."version",
        v."description",
        v."manifest_json",
        v."published_at",
        v."published_by",
        CASE WHEN $1::jsonb ? 'archive_available' THEN v."archive_available" ELSE false END,
        gen_random_uuid()::text,
        $2::bytea
FROM jsonb_populate_record(NULL::"LiteLLM_ClaudeCodePluginVersion", $1::jsonb) AS v
