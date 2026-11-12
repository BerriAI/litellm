-- route_pin_set: pins a session to a model group for a while.
-- KEYS: pin. ARGV: group, ttl ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
