SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT tag_name, to_char(created_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS') AS created_at
FROM "LiteLLM_TagTable"
WHERE tag_name = ANY($1::text[])
) AS result
