SELECT EXISTS (
    SELECT 1 FROM pg_catalog.pg_partitioned_table pt
    JOIN pg_catalog.pg_class c ON c.oid = pt.partrelid
    JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
    WHERE c.relname = 'LiteLLM_SpendLogs' AND n.nspname = current_schema()
) AS "partitioned!"
