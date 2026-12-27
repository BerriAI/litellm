UPDATE "LiteLLM_ResourceDiscoveryInventory" i
SET missing_since=$1 WHERE source_id=$2 AND resource_type='agent' AND missing_since IS NULL
AND NOT EXISTS (SELECT FROM discovery_observed o WHERE o.external_id=i.external_id)
