WITH result AS (
WITH SpendByModelApiKey AS (
    SELECT
        sl.api_key,
        sl.team_id,
        sl.model,
        SUM(sl.spend) AS model_cost,
        SUM(sl.prompt_tokens) AS model_input_tokens,
        SUM(sl.completion_tokens) AS model_output_tokens
    FROM
        "LiteLLM_SpendLogs" sl
    WHERE
        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
        AND (
            sl.organization_id = $3
            OR (
                (sl.organization_id IS NULL OR sl.organization_id = '')
                AND sl.team_id = ANY($4::text[])
            )
        )
    GROUP BY
        sl.api_key,
        sl.team_id,
        sl.model
)
SELECT
    api_key,
    SUM(model_cost) AS total_cost,
    SUM(model_input_tokens) AS total_input_tokens,
    SUM(model_output_tokens) AS total_output_tokens,
    jsonb_agg(jsonb_build_object(
        'team_id', team_id,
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
