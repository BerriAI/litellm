SELECT to_jsonb(r) || jsonb_build_object(
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb)
) AS "row!: crate::RawJson"
FROM "LiteLLM_EndUserTable" AS r
WHERE r."budget_id" = ANY($1::text[])
