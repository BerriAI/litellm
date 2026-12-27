SELECT jsonb_build_object(
    'job_id', job_id, '_count', jsonb_build_object('_all', count(*)),
    '_sum', jsonb_build_object('judge_cost', sum(judge_cost), 'shadow_cost', sum(shadow_cost),
                               'shadow_classifier_cost', sum(shadow_classifier_cost))
) AS "row!: crate::RawJson"
FROM "LiteLLM_ShadowEvalAttempt"
WHERE job_id = ANY($1::text[])
GROUP BY job_id
