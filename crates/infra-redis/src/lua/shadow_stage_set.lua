-- shadow_stage_set: replaces the sealed replay body of a sampled request.
-- KEYS: stage. ARGV: sealed bytes, ttl ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
