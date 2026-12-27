UPDATE "LiteLLM_ResourceDiscoverySource" SET retry_after=greatest(retry_after,$1)
WHERE source_id=$2
