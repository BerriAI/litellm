DELETE FROM "LiteLLM_AutoRouterDailySpend"
WHERE ("date", "api_key", "user_id", "router_name", "router_type") IN (
    SELECT "date", "api_key", "user_id", "router_name", "router_type" FROM "LiteLLM_AutoRouterDailySpend"
    WHERE "date" < $1
    LIMIT $2
)
