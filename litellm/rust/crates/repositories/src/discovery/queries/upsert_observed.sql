INSERT INTO "LiteLLM_ResourceDiscoveryInventory" AS i
(source_id,resource_type,external_id,name,version,first_seen,last_seen)
SELECT $2,'agent',external_id,name,version,$1,$1 FROM discovery_observed
ON CONFLICT (source_id,resource_type,external_id) DO UPDATE
SET name=excluded.name,version=excluded.version,last_seen=excluded.last_seen,missing_since=NULL
WHERE (i.name,i.version) IS DISTINCT FROM (excluded.name,excluded.version) OR i.missing_since IS NOT NULL
