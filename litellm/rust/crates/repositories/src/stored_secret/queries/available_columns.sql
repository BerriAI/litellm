SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT table_name, column_name FROM information_schema.columns WHERE table_schema = ANY (current_schemas(false))
) AS result
