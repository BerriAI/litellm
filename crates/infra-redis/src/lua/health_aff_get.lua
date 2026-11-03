-- health_aff_get: the deployment an affinity key points at, or nil.
-- KEYS: affinity.
return redis.call('GET', KEYS[1])
