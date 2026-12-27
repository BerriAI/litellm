UPDATE "LiteLLM_ResourceDiscoverySource"
SET expires=clock_timestamp()+make_interval(secs=>$1)
WHERE source_id=$2 AND expires>clock_timestamp()
