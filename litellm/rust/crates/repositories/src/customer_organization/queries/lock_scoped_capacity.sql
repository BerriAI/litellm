SELECT 1 AS locked FROM pg_advisory_xact_lock(hashtextextended($1, $2))
