WITH expired AS (
DELETE FROM "LiteLLM_ResourceDiscoveryInventory" WHERE ctid IN (
  SELECT i.ctid FROM "LiteLLM_ResourceDiscoveryInventory" i
  JOIN "LiteLLM_ResourceDiscoverySource" s USING(source_id)
  WHERE i.resource_type='agent' AND s.resource_type=i.resource_type
  AND i.missing_since<=$1 ORDER BY i.missing_since LIMIT 500)
RETURNING source_id)
UPDATE "LiteLLM_ResourceDiscoverySource" SET inventory_revision=inventory_revision+1
WHERE source_id IN (SELECT source_id FROM expired)
