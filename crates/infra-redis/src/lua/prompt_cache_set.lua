-- prompt_cache_set: stores one observation for the retention period.
-- KEYS: observation. ARGV: record json, retention ms.
redis.call('SET', KEYS[1], ARGV[1], 'PX', ARGV[2])
return 1
