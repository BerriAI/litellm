DELETE FROM "LiteLLM_AutoRouterUserSession"
WHERE ("user_id", "api_key", "session_id", "router_name") IN (
    SELECT "user_id", "api_key", "session_id", "router_name" FROM "LiteLLM_AutoRouterUserSession"
    WHERE "last_turn_at" < $1
    LIMIT $2
)
