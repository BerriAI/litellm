DELETE FROM "LiteLLM_AutoRouterSession"
WHERE ("api_key", "session_id", "router_name") IN (
    SELECT "api_key", "session_id", "router_name" FROM "LiteLLM_AutoRouterSession"
    WHERE "last_turn_at" < $1
    LIMIT $2
)
