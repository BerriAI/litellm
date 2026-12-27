SELECT count(*) AS "remaining!" FROM (
    SELECT "user_id", "api_key", "session_id", "router_name" FROM "LiteLLM_AutoRouterUserSession"
    WHERE "last_turn_at" < $1
    LIMIT $2
) capped
