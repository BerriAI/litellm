SELECT COUNT(*) AS "count!" FROM "LiteLLM_SpendLogs"
WHERE session_id = $1 AND ($2::boolean OR "user" = $3::text OR team_id = ANY($4::text[]))
