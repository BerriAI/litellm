SELECT source_id, count(*) AS "total!"
FROM "LiteLLM_ResourceDiscoveryInventory" WHERE source_id=ANY($1::uuid[])
AND resource_type='agent' AND (missing_since IS NOT NULL)=$2 GROUP BY source_id
