-- cache put: stores the entry bytes with a lifetime.
-- KEYS: entry; ARGV: bytes, ttl ms. Reply: OK.
return redis.call('SET', KEYS[1], ARGV[1], 'PX', tonumber(ARGV[2]))
