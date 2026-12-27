WITH result AS (
WITH SpendByModelApiKey AS (
    SELECT
        sl.api_key,
        sl.model,
        SUM(sl.spend) AS model_cost,
        SUM(sl.prompt_tokens) AS model_input_tokens,
        SUM(sl.completion_tokens) AS model_output_tokens
    FROM
        "LiteLLM_SpendLogs" sl
    WHERE
        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
        AND sl.api_key = $3
        AND ($4::text IS NULL OR sl.team_id = $4)
        AND ($5::text IS NULL OR sl.end_user = $5)
    GROUP BY
        sl.api_key,
        sl.model
)
SELECT
    api_key,
    SUM(model_cost) AS total_cost,
    SUM(model_input_tokens) AS total_input_tokens,
    SUM(model_output_tokens) AS total_output_tokens,
    jsonb_agg(jsonb_build_object(
        'model', model,
        'total_cost', model_cost,
        'total_input_tokens', model_input_tokens,
        'total_output_tokens', model_output_tokens
    )) AS model_details
FROM
    SpendByModelApiKey
GROUP BY
    api_key
ORDER BY
    total_cost DESC
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
