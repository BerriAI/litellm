-- route_pin_get: the model group a session is pinned to, or nil.
-- KEYS: pin.
return redis.call('GET', KEYS[1])
