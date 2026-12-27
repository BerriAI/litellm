SELECT to_jsonb(r) || jsonb_build_object(
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'before_value', r."before_value"::text,
    'updated_values', r."updated_values"::text
) AS "row!: crate::RawJson"
FROM "LiteLLM_AuditLog" AS r
WHERE (($1::jsonb ->> 'changed_by') IS NULL OR r.changed_by = ($1::jsonb ->> 'changed_by'))
    AND (($1::jsonb ->> 'changed_by_api_key') IS NULL OR r.changed_by_api_key = ($1::jsonb ->> 'changed_by_api_key'))
    AND (($1::jsonb ->> 'action') IS NULL OR r.action = ($1::jsonb ->> 'action'))
    AND (($1::jsonb ->> 'table_name') IS NULL OR r.table_name = ($1::jsonb ->> 'table_name'))
    AND (($1::jsonb ->> 'object_id') IS NULL OR r.object_id = ($1::jsonb ->> 'object_id'))
    AND (($1::jsonb ->> 'start_date') IS NULL OR r.updated_at >= (($1::jsonb ->> 'start_date')::timestamptz AT TIME ZONE 'UTC'))
    AND (($1::jsonb ->> 'end_date') IS NULL OR r.updated_at <= (($1::jsonb ->> 'end_date')::timestamptz AT TIME ZONE 'UTC'))
    AND (($1::jsonb ->> 'object_team_id') IS NULL OR (jsonb_typeof(r.before_value -> 'team_id') = 'string' AND r.before_value ->> 'team_id' LIKE '%' || ($1::jsonb ->> 'object_team_id') || '%')
        OR (jsonb_typeof(r.updated_values -> 'team_id') = 'string' AND r.updated_values ->> 'team_id' LIKE '%' || ($1::jsonb ->> 'object_team_id') || '%'))
    AND (($1::jsonb ->> 'object_key_hash') IS NULL OR (jsonb_typeof(r.before_value -> 'token') = 'string' AND r.before_value ->> 'token' LIKE '%' || ($1::jsonb ->> 'object_key_hash') || '%')
        OR (jsonb_typeof(r.updated_values -> 'token') = 'string' AND r.updated_values ->> 'token' LIKE '%' || ($1::jsonb ->> 'object_key_hash') || '%'))
    AND (($1::jsonb ->> 'search') IS NULL
        OR ($1::jsonb ->> 'search') IN (r.id, r.changed_by, r.object_id)
        OR ($2::text[] IS NULL AND r.changed_by_api_key = ($1::jsonb ->> 'search')))
    AND ($2::text[] IS NULL OR (
        r.table_name = ANY($2)
        AND r.changed_by_api_key IS DISTINCT FROM ($1::jsonb ->> 'search')
        AND r.changed_by_api_key IS DISTINCT FROM ($1::jsonb ->> 'changed_by')
    ))
ORDER BY
    CASE WHEN $4::bool IS FALSE THEN CASE $3::text
        WHEN 'id' THEN r.id
        WHEN 'changed_by' THEN r.changed_by
        WHEN 'changed_by_api_key' THEN r.changed_by_api_key
        WHEN 'action' THEN r.action
        WHEN 'table_name' THEN r.table_name
        WHEN 'object_id' THEN r.object_id
    END END ASC,
    CASE WHEN $4::bool IS FALSE AND $3 = 'updated_at' THEN r.updated_at END ASC,
    CASE WHEN $4::bool IS FALSE AND $3 = 'before_value' THEN r.before_value END ASC,
    CASE WHEN $4::bool IS FALSE AND $3 = 'updated_values' THEN r.updated_values END ASC,
    CASE WHEN $4::bool IS TRUE THEN CASE $3::text
        WHEN 'id' THEN r.id
        WHEN 'changed_by' THEN r.changed_by
        WHEN 'changed_by_api_key' THEN r.changed_by_api_key
        WHEN 'action' THEN r.action
        WHEN 'table_name' THEN r.table_name
        WHEN 'object_id' THEN r.object_id
    END END DESC,
    CASE WHEN $4::bool IS TRUE AND $3 = 'updated_at' THEN r.updated_at END DESC,
    CASE WHEN $4::bool IS TRUE AND $3 = 'before_value' THEN r.before_value END DESC,
    CASE WHEN $4::bool IS TRUE AND $3 = 'updated_values' THEN r.updated_values END DESC
LIMIT $5::int OFFSET $6::bigint
