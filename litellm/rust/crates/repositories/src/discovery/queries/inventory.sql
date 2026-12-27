SELECT to_jsonb(i) AS "agent!: RawJson"
FROM "LiteLLM_ResourceDiscoveryInventory" AS i
WHERE source_id=ANY($1::uuid[]) AND resource_type='agent' AND (missing_since IS NOT NULL)=$2
AND ($3::uuid IS NULL OR (source_id,external_id)>($3::uuid,$4::text))
ORDER BY source_id,external_id LIMIT 101
