SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT server_id, to_jsonb(s) -> 'additional_auth' AS additional_auth,
        to_char(updated_at, 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"') AS updated_at FROM "LiteLLM_MCPServerTable" s WHERE server_id = ANY($1::text[]) AND to_jsonb(s) ->> 'additional_auth' IS NOT NULL
) AS result
