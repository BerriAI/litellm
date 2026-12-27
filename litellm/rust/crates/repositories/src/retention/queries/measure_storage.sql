SELECT coalesce(sum(pg_total_relation_size(s.relid)), 0)::bigint AS "allocated_bytes!",
       coalesce(sum(s.n_live_tup), 0)::bigint AS "live_rows!",
       coalesce(sum(s.n_dead_tup), 0)::bigint AS "dead_rows!",
       coalesce(sum(s.n_tup_ins), 0)::bigint AS "inserted_total!",
       coalesce(sum(s.n_tup_del), 0)::bigint AS "deleted_total!"
FROM pg_stat_user_tables s
WHERE s.schemaname = current_schema()
  AND (
    s.relname = ANY($1::text[])
    OR s.relid IN (
      SELECT i.inhrelid FROM pg_inherits i
      JOIN pg_class p ON p.oid = i.inhparent
      JOIN pg_namespace n ON n.oid = p.relnamespace
      WHERE p.relname = ANY($1::text[]) AND n.nspname = current_schema()
    )
  )
