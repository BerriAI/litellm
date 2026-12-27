WITH totals AS (
    SELECT date, api_key, user_id, router_name, router_type, SUM(covered_delta)::int AS covered_delta,
        SUM(actual_delta) AS actual_delta, SUM(savings_delta) AS savings_delta
    FROM jsonb_to_recordset($1::jsonb) AS x(
        date text, api_key text, user_id text, router_name text, router_type text,
        covered_delta int, actual_delta float8, savings_delta float8
    )
    WHERE date IS NOT NULL
    GROUP BY date, api_key, user_id, router_name, router_type
)
UPDATE "LiteLLM_AutoRouterDailySpend" AS day
SET saved_spend = day.saved_spend + totals.savings_delta,
    savings_estimated_turns = day.savings_estimated_turns + totals.covered_delta,
    savings_estimated_actual_spend = day.savings_estimated_actual_spend + totals.actual_delta,
    savings_estimated_saved_spend = day.savings_estimated_saved_spend + totals.savings_delta
FROM totals
WHERE day.date = totals.date AND day.api_key = totals.api_key AND day.user_id = totals.user_id
    AND day.router_name = totals.router_name AND day.router_type = totals.router_type
