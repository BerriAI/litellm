-- session summary record: one request, its cost units and the served model, then the lifetime.
-- KEYS: summary hash; ARGV: cost units, served model, ttl seconds. Reply: OK.
redis.call('HINCRBY', KEYS[1], 'requests', 1)
redis.call('HINCRBY', KEYS[1], 'cost_units', tonumber(ARGV[1]))
redis.call('HSET', KEYS[1], 'last_served_model', ARGV[2])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return 'OK'
