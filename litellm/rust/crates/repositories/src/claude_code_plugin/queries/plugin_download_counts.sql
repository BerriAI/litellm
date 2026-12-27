SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT p.id, p.anonymous_download_count + COUNT(d.id) AS download_count
    FROM "LiteLLM_ClaudeCodePluginTable" p
    LEFT JOIN "LiteLLM_ClaudeCodePluginDownload" d ON d.plugin_id = p.id
    WHERE p.id = ANY($1::text[])
    GROUP BY p.id
) AS result
