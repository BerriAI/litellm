SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT keys.digest,
    first_row.key_alias AS first_alias,
    last_row.key_alias AS last_alias,
    first_row.team_id AS first_team,
    last_row.team_id AS last_team,
    first_row.user_id AS first_owner,
    last_row.user_id AS last_owner
FROM unnest($1::text[]) AS keys(digest)
LEFT JOIN LATERAL (
    SELECT "startTime", key_alias, team_id, user_id
    FROM (
        SELECT "startTime",
            NULLIF(metadata->>'user_api_key_alias', '') AS key_alias,
            COALESCE(NULLIF(team_id, ''), NULLIF(metadata->>'user_api_key_team_id', '')) AS team_id,
            COALESCE(NULLIF("user", ''), NULLIF(metadata->>'user_api_key_user_id', '')) AS user_id
        FROM (
            SELECT "startTime", metadata, team_id, "user"
            FROM "LiteLLM_SpendLogs"
            WHERE api_key = keys.digest
              AND "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC')
              AND "startTime" < ($3::timestamptz AT TIME ZONE 'UTC')
            ORDER BY "startTime" ASC
            LIMIT $4::bigint
        ) edge
    ) named
    WHERE COALESCE(key_alias, user_id, team_id) IS NOT NULL
    ORDER BY "startTime" ASC
    LIMIT 1
    ) first_row ON true
LEFT JOIN LATERAL (
    SELECT COALESCE(first_row."startTime", (
        SELECT "startTime"
        FROM "LiteLLM_SpendLogs"
        WHERE api_key = keys.digest
          AND "startTime" >= ($2::timestamptz AT TIME ZONE 'UTC')
          AND "startTime" < ($3::timestamptz AT TIME ZONE 'UTC')
        ORDER BY "startTime" ASC
        OFFSET ($4::bigint - 1)
        LIMIT 1
    )) AS stopped_at
) oldest_probe ON true
LEFT JOIN LATERAL (
    SELECT "startTime", key_alias, team_id, user_id
    FROM (
        SELECT "startTime",
            NULLIF(metadata->>'user_api_key_alias', '') AS key_alias,
            COALESCE(NULLIF(team_id, ''), NULLIF(metadata->>'user_api_key_team_id', '')) AS team_id,
            COALESCE(NULLIF("user", ''), NULLIF(metadata->>'user_api_key_user_id', '')) AS user_id
        FROM (
            SELECT "startTime", metadata, team_id, "user"
            FROM "LiteLLM_SpendLogs"
            WHERE api_key = keys.digest
              AND "startTime" >= oldest_probe.stopped_at
              AND "startTime" < ($3::timestamptz AT TIME ZONE 'UTC')
            ORDER BY "startTime" DESC
            LIMIT $4::bigint
        ) edge
    ) named
    WHERE COALESCE(key_alias, user_id, team_id) IS NOT NULL
    ORDER BY "startTime" DESC
    LIMIT 1
    ) last_row ON true
) AS result
