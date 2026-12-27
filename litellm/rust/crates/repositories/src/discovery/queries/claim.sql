UPDATE "LiteLLM_ResourceDiscoverySource" AS s
SET scan_id=$1,expires=$2,attempted=$3 WHERE source_id=$4
RETURNING to_jsonb(s) AS "record!: RawJson"
