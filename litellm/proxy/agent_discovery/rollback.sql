SET LOCAL lock_timeout = '1s';
SELECT pg_advisory_xact_lock(56290311);
DO $$
BEGIN
    IF obj_description(to_regnamespace('discovery'), 'pg_namespace')
       IS DISTINCT FROM 'LiteLLM agent inventory v1' THEN
        RAISE EXCEPTION 'Refusing to rename an unrelated schema';
    END IF;
    ALTER SCHEMA discovery RENAME TO discovery_retained;
END
$$;
