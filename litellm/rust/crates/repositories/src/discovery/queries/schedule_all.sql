UPDATE "LiteLLM_ResourceDiscoverySource" SET due=$1
WHERE resource_type='agent' AND due>$1
