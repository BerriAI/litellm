INSERT INTO "LiteLLM_ResourceDiscoverySource" AS s
(source_id,name,credential_name,scope,provider,resource_type,account,project,region,
 project_number,interval_seconds,due)
VALUES ($1,$2,$3,$4,$5,'agent',$6,$7,$8,$9,$10,$11)
RETURNING to_jsonb(s) AS "record!: RawJson"
