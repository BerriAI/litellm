-- smart_adaptive_session_get: the sealed context an adaptive router session left, or nil.
-- KEYS: context.
return redis.call('GET', KEYS[1])
