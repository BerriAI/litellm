SELECT jsonb_build_object(
    'tag', tag,
    '_min', jsonb_build_object('created_at', to_char(MIN(created_at), 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')),
    '_max', jsonb_build_object('updated_at', to_char(MAX(updated_at), 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'))
) AS "row!: crate::RawJson"
FROM "LiteLLM_DailyTagSpend"
WHERE tag IS NOT NULL AND ($1::text[] IS NULL OR api_key = ANY($1))
    AND ($2::text IS NULL OR $3::text IS NULL OR date BETWEEN $2 AND $3)
GROUP BY tag
