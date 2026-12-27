SELECT to_jsonb(result) || jsonb_build_object('start_time', to_char(result."start_time", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'end_time', to_char(result."end_time", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT request_id, "startTime" AS start_time, "endTime" AS end_time,
       model, model_id, custom_llm_provider, spend,
       CASE WHEN jsonb_typeof(metadata->'usage_object') = 'object'
            THEN metadata->'usage_object' END AS usage_object,
       CASE WHEN jsonb_typeof(metadata->'cost_breakdown') = 'object'
            THEN metadata->'cost_breakdown' END AS cost_breakdown,
       CASE WHEN jsonb_typeof(metadata->'litellm_gateway_injected_cache') = 'string'
            THEN metadata->>'litellm_gateway_injected_cache' END AS gateway_marker
FROM "LiteLLM_SpendLogs"
WHERE "startTime" >= ($1::text::timestamptz AT TIME ZONE 'UTC')
  AND "startTime" <= ($2::text::timestamptz AT TIME ZONE 'UTC')
  AND COALESCE(LOWER(cache_hit), 'false') != 'true'
  AND (CASE $6::text
        WHEN 'all' THEN ((jsonb_typeof(metadata->'litellm_gateway_injected_cache') = 'string' AND (metadata->>'litellm_gateway_injected_cache' = '' OR metadata->>'litellm_gateway_injected_cache' = model_id)) OR TRUNC(COALESCE(NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,cache_read_input_tokens}') = 'number' THEN (metadata #> '{usage_object,cache_read_input_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,cache_read_input_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,cache_read_input_tokens}' = 'false'::jsonb THEN 0 END), 0), NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,prompt_tokens_details,cached_tokens}') = 'number' THEN (metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' = 'false'::jsonb THEN 0 END), 0), 0)) > 0 OR TRUNC(COALESCE(NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,cache_creation_input_tokens}') = 'number' THEN (metadata #> '{usage_object,cache_creation_input_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,cache_creation_input_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,cache_creation_input_tokens}' = 'false'::jsonb THEN 0 END), 0), NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,prompt_tokens_details,cache_write_tokens}') = 'number' THEN (metadata #> '{usage_object,prompt_tokens_details,cache_write_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,prompt_tokens_details,cache_write_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,prompt_tokens_details,cache_write_tokens}' = 'false'::jsonb THEN 0 END), 0), NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,prompt_tokens_details,cache_creation_tokens}') = 'number' THEN (metadata #> '{usage_object,prompt_tokens_details,cache_creation_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,prompt_tokens_details,cache_creation_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,prompt_tokens_details,cache_creation_tokens}' = 'false'::jsonb THEN 0 END), 0), 0)) > 0)
        WHEN 'injected' THEN (jsonb_typeof(metadata->'litellm_gateway_injected_cache') = 'string' AND (metadata->>'litellm_gateway_injected_cache' = '' OR metadata->>'litellm_gateway_injected_cache' = model_id))
        WHEN 'hits' THEN TRUNC(COALESCE(NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,cache_read_input_tokens}') = 'number' THEN (metadata #> '{usage_object,cache_read_input_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,cache_read_input_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,cache_read_input_tokens}' = 'false'::jsonb THEN 0 END), 0), NULLIF((CASE WHEN jsonb_typeof(metadata #> '{usage_object,prompt_tokens_details,cached_tokens}') = 'number' THEN (metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' #>> '{}')::numeric WHEN metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' = 'true'::jsonb THEN 1 WHEN metadata #> '{usage_object,prompt_tokens_details,cached_tokens}' = 'false'::jsonb THEN 0 END), 0), 0)) > 0
        ELSE FALSE END)
  AND ($4::text::timestamptz IS NULL OR
       ("startTime", request_id) < (($4::text::timestamptz AT TIME ZONE 'UTC'), $5::text))
ORDER BY "startTime" DESC, request_id DESC
LIMIT $3::integer
) AS result
