SELECT COUNT(*) AS "count!"
FROM "LiteLLM_BudgetTable"
WHERE NOT EXISTS (
    SELECT 1 FROM jsonb_array_elements($1::jsonb) AS terms(item)
    WHERE (CASE item ->> 'key'
        WHEN 'budget_duration.in' THEN budget_duration IN (SELECT jsonb_array_elements_text(item->'value'))
        WHEN 'budget_duration.is_null' THEN (budget_duration IS NULL) = (item->>'value')::boolean
        WHEN 'max_budget.gte' THEN max_budget >= (item->>'value')::double precision
        WHEN 'max_budget.lte' THEN max_budget <= (item->>'value')::double precision
        WHEN 'max_budget.is_null' THEN (max_budget IS NULL) = (item->>'value')::boolean
        WHEN 'created_at.gte' THEN created_at >= ((item->>'value')::timestamptz AT TIME ZONE 'UTC')
        WHEN 'created_at.lte' THEN created_at <= ((item->>'value')::timestamptz AT TIME ZONE 'UTC')
        WHEN 'search' THEN EXISTS (
            SELECT 1 FROM jsonb_array_elements(item -> 'value') AS targets(entry)
            WHERE entry->>0 = 'budget_id' AND budget_id ILIKE (entry->>1) ESCAPE '\'
        )
    END) IS NOT TRUE
)
