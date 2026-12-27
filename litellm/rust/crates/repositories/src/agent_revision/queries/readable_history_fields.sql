SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT attname::text AS column_name FROM pg_catalog.pg_attribute WHERE attrelid = to_regclass('"LiteLLM_AgentRevision"') AND attname IN ('id', 'config') AND NOT attisdropped AND has_column_privilege(attrelid, attnum, 'SELECT')
) AS result
