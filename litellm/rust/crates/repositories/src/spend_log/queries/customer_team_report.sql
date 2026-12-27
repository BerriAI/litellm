WITH result AS (
WITH SpendByModelApiKey AS (
    SELECT
        date_trunc('day', sl."startTime") AS group_by_day,
        COALESCE(tt.team_alias, 'Unassigned Team') AS team_name,
        sl.end_user AS customer,
        sl.model,
        sl.api_key,
        SUM(sl.spend) AS model_api_spend,
        SUM(sl.total_tokens) AS model_api_tokens
    FROM
        "LiteLLM_SpendLogs" sl
    LEFT JOIN
        "LiteLLM_TeamTable" tt
    ON
        sl.team_id = tt.team_id
    WHERE
        sl."startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
        AND sl."startTime" <  (($2::timestamptz + INTERVAL '1 day') AT TIME ZONE 'UTC')
        AND sl.team_id = $3
        AND sl.end_user = $4
    GROUP BY
        date_trunc('day', sl."startTime"),
        tt.team_alias,
        sl.end_user,
        sl.model,
        sl.api_key
)
    SELECT
        group_by_day,
        jsonb_agg(jsonb_build_object(
            'team_name', team_name,
            'customer', customer,
            'total_spend', total_spend,
            'metadata', metadata
        )) AS teams_customers
    FROM (
        SELECT
            group_by_day,
            team_name,
            customer,
            SUM(model_api_spend) AS total_spend,
            jsonb_agg(jsonb_build_object(
                'model', model,
                'api_key', api_key,
                'spend', model_api_spend,
                'total_tokens', model_api_tokens
            )) AS metadata
        FROM
            SpendByModelApiKey
        GROUP BY
            group_by_day,
            team_name,
            customer
    ) AS aggregated
    GROUP BY
        group_by_day
    ORDER BY
        group_by_day
)
SELECT to_jsonb(result) || jsonb_build_object('group_by_day', to_char(result."group_by_day", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson" FROM result
