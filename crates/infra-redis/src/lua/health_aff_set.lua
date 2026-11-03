-- health_aff_set: points an affinity key at a deployment for a while.
-- KEYS: affinity. ARGV: deployment, ttl ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
