SELECT to_jsonb(result) || jsonb_build_object('created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'ends_at', to_char(result."ends_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'stopped_at', to_char(result."stopped_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT * FROM "LiteLLM_ShadowEvalJob"
WHERE group_id IN (
    SELECT group_id FROM "LiteLLM_ShadowEvalJob" WHERE target_type = $2 AND target_id = $3
    GROUP BY group_id ORDER BY MAX(created_at) DESC LIMIT $1::int
)
) AS result
