SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT set_config('work_mem','1MB',true) AS work_mem, set_config('max_parallel_workers_per_gather','0',true) AS workers
) AS result
