SELECT to_jsonb(result) || jsonb_build_object('published_at', to_char(result."published_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT v.id, v.version, v.description, COALESCE(v.manifest_json, '{}')::jsonb AS manifest,
          v.published_at, v.published_by, v.archive_available
   FROM "LiteLLM_ClaudeCodePluginVersion" v JOIN "LiteLLM_ClaudeCodePluginTable" p ON p.id = v.plugin_id
   WHERE p.id = $1 AND p.enabled = $2
ORDER BY v.published_at DESC NULLS LAST, v.id DESC LIMIT $3 OFFSET $4
) AS result
