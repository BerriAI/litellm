SELECT to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
FROM "LiteLLM_EndUserTable" AS r
WHERE r.user_id > $1 AND (r.budget_id = ANY($2::text[]) OR ($3 AND r.budget_id IS NULL))
    AND (NOT $4 OR r.spend > 0)
ORDER BY r.user_id ASC LIMIT $5
