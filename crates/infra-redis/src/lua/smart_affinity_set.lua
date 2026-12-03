-- smart_affinity_set: pins a session to a model group for a while.
-- KEYS: pin. ARGV: value, ttl ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
