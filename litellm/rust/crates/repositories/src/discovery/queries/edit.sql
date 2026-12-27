UPDATE "LiteLLM_ResourceDiscoverySource" AS s SET name=$1,interval_seconds=$2,credential_name=$3,
state=$4,revision=revision+1,
result=CASE WHEN $5 THEN NULL ELSE result END,error=CASE WHEN $5 THEN NULL ELSE error END,
due=CASE WHEN scan_id IS NULL THEN $6 ELSE due END,crashes=0 WHERE source_id=$7
RETURNING to_jsonb(s) AS "record!: RawJson"
