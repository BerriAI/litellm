SELECT EXISTS (
    SELECT 1 FROM pg_indexes
    WHERE schemaname = current_schema() AND indexname = 'LiteLLM_DailyTeamSpend_dimensions_key'
) AS "wide!"
