SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT entity_type, entity_id, window_duration FROM "LiteLLM_BudgetWindowSpend" WHERE (entity_type, entity_id, window_duration) IN (SELECT * FROM unnest($1::text[], $2::text[], $3::text[]))
) AS result
