SELECT to_jsonb(s) AS "record!: RawJson"
FROM "LiteLLM_ResourceDiscoverySource" AS s
WHERE scan_id IS NOT NULL
LIMIT 1
