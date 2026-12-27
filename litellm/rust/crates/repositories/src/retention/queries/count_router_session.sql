SELECT count(*) AS "remaining!" FROM (
    SELECT "api_key", "session_id", "router_name" FROM "LiteLLM_AutoRouterSession"
    WHERE "last_turn_at" < $1
    LIMIT $2
) capped
