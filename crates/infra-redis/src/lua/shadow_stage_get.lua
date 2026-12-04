-- shadow_stage_get: the sealed replay body of a sampled request, or nil.
-- KEYS: stage.
return redis.call('GET', KEYS[1])
