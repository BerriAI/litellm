UPDATE "LiteLLM_ResourceDiscoverySource"
SET scan_id=NULL,expires=NULL,result=$1,error=$2,due=$3,failures=$4,crashes=$5,
    retry_after=greatest(retry_after,$6),state=CASE WHEN $7 THEN 'paused' ELSE state END,
    revision=revision+CASE WHEN $7 AND state<>'paused' THEN 1 ELSE 0 END,
    successful_finish=CASE WHEN $8 THEN clock_timestamp() ELSE successful_finish END
WHERE source_id=$9
