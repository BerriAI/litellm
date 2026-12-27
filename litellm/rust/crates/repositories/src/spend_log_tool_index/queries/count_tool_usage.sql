SELECT count(*) AS "count!"
FROM "LiteLLM_SpendLogToolIndex" AS r
WHERE r."tool_name" = $1
  AND ($2::timestamptz IS NULL OR r."start_time" >= ($2 AT TIME ZONE 'UTC'))
  AND ($3::timestamptz IS NULL OR r."start_time" <= ($3 AT TIME ZONE 'UTC'))
