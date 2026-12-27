UPDATE "LiteLLM_ResourceDiscoverySource" SET inventory_revision=inventory_revision+1
WHERE source_id=$1
