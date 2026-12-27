UPDATE "LiteLLM_CronJob" SET ttl = (NOW() AT TIME ZONE 'UTC')
WHERE cronjob_id = 'accounting_delivery' AND pod_id = $1 AND last_updated::text = $2
