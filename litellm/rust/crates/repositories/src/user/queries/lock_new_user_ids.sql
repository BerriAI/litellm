SELECT pg_advisory_xact_lock(1970496882, key) IS NULL AS "locked!"
FROM (SELECT DISTINCT hashtext(user_id) AS key FROM unnest($1::text[]) AS user_id ORDER BY key) AS keys
