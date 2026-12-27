SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT DISTINCT
    jsonb_array_elements_text(request_tags) AS individual_request_tag
FROM "LiteLLM_SpendLogs"
) AS result
