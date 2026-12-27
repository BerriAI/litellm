UPDATE "LiteLLM_ResourceDiscoveryInventory" SET last_seen=$1
WHERE source_id=$2 AND resource_type='agent' AND missing_since IS NULL AND last_seen<>$1
