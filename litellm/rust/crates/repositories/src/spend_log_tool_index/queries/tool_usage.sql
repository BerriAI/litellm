SELECT to_jsonb(r) || jsonb_build_object(
    'start_time', to_char(r."start_time", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_SpendLogToolIndex" AS r
WHERE r."tool_name" = $1
  AND ($2::timestamptz IS NULL OR r."start_time" >= ($2 AT TIME ZONE 'UTC'))
  AND ($3::timestamptz IS NULL OR r."start_time" <= ($3 AT TIME ZONE 'UTC'))
ORDER BY r."start_time" DESC LIMIT $4 OFFSET $5
