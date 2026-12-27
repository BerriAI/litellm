SELECT EXISTS (
    SELECT 1 FROM "LiteLLM_ResourceDiscoverySource" WHERE source_id=$1 AND expires>clock_timestamp()
) AS "live!"
