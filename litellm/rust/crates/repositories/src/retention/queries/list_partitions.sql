SELECT c.relname::text AS "name!", pg_catalog.pg_get_expr(c.relpartbound, c.oid) AS "bound!"
FROM pg_catalog.pg_inherits i
JOIN pg_catalog.pg_class c ON c.oid = i.inhrelid
JOIN pg_catalog.pg_class p ON p.oid = i.inhparent
JOIN pg_catalog.pg_namespace n ON n.oid = p.relnamespace
WHERE p.relname = 'LiteLLM_SpendLogs' AND n.nspname = current_schema()
  AND c.relnamespace = p.relnamespace AND c.relispartition
