DO $$
DECLARE
    args jsonb := pg_catalog.convert_from(
        pg_catalog.decode(pg_catalog.current_setting('litellm.retention_partition'), 'hex'), 'UTF8'
    )::jsonb;
    parent_table regclass := pg_catalog.format('%I.%I', current_schema(), 'LiteLLM_SpendLogs')::regclass;
    child_table text := pg_catalog.format('%I.%I', current_schema(), args ->> 'name');
    default_table regclass;
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_catalog.pg_inherits
        WHERE inhparent = parent_table AND inhrelid = pg_catalog.to_regclass(child_table)
    ) THEN
        RETURN;
    END IF;
    EXECUTE pg_catalog.format('LOCK TABLE ONLY %s IN SHARE UPDATE EXCLUSIVE MODE', parent_table);
    IF EXISTS (
        SELECT 1 FROM pg_catalog.pg_inherits
        WHERE inhparent = parent_table AND inhrelid = pg_catalog.to_regclass(child_table)
    ) THEN
        RETURN;
    END IF;
    SELECT partdefid::regclass INTO default_table
    FROM pg_catalog.pg_partitioned_table WHERE partrelid = parent_table AND partdefid <> 0;
    IF default_table IS NOT NULL THEN
        EXECUTE pg_catalog.format('LOCK TABLE ONLY %s IN ACCESS EXCLUSIVE MODE', default_table);
    END IF;
    EXECUTE pg_catalog.format('CREATE TABLE %s (LIKE %s INCLUDING ALL)', child_table, parent_table);
    EXECUTE pg_catalog.format(
        'ALTER TABLE %s ATTACH PARTITION %s FOR VALUES FROM (%L) TO (%L)',
        parent_table, child_table, args ->> 'lower', args ->> 'upper'
    );
END
$$
