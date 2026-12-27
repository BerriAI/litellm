SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT DISTINCT value
    FROM (
        SELECT facet.value
        FROM "LiteLLM_SpendLogs"
        CROSS JOIN LATERAL (VALUES (CASE WHEN $3::bool THEN end_user ELSE "user" END)) AS facet(value)
        WHERE "startTime" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "startTime" <= ($2::timestamptz AT TIME ZONE 'UTC')
          AND facet.value <> ''
          AND ($4::text IS NULL OR facet.value ILIKE $4 ESCAPE '\')
          AND ($5::bool OR "user" = $6::text OR team_id = ANY($7::text[]))
        ORDER BY "startTime" DESC, request_id DESC
        LIMIT $8
    ) recent
    ORDER BY value
    LIMIT $9 OFFSET $10
) AS result
