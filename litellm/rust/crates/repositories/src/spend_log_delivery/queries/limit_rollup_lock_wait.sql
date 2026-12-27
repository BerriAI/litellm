SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT set_config('lock_timeout', $1::int::text || 'ms', true) AS timeout
) AS result
