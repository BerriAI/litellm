DO $$
DECLARE
    args jsonb := pg_catalog.convert_from(
        pg_catalog.decode(pg_catalog.current_setting('litellm.retention_partition'), 'hex'), 'UTF8'
    )::jsonb;
    parent_table regclass := pg_catalog.format('%I.%I', current_schema(), 'LiteLLM_SpendLogs')::regclass;
    child_table text := pg_catalog.format('%I.%I', current_schema(), args ->> 'name');
BEGIN
    EXECUTE pg_catalog.format('LOCK TABLE ONLY %s IN ACCESS EXCLUSIVE MODE', parent_table);
    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_inherits i
        JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid
        WHERE i.inhparent = parent_table AND c.oid = pg_catalog.to_regclass(child_table)
          AND c.relispartition AND pg_catalog.pg_get_expr(c.relpartbound, c.oid) = args ->> 'bound'
          AND args ->> 'bound' <> 'DEFAULT'
    ) THEN
        RAISE EXCEPTION 'Spend log partition changed since the retention scan';
    END IF;
    EXECUTE pg_catalog.format('DROP TABLE %s', child_table);
END
$$
