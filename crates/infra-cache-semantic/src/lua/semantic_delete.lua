-- semantic cache delete: removes one entry of a namespace.
-- KEYS: vectors hash, payloads hash, expiry zset, order zset; ARGV: id. Reply: 1.
redis.call('HDEL', KEYS[1], ARGV[1])
redis.call('HDEL', KEYS[2], ARGV[1])
redis.call('ZREM', KEYS[3], ARGV[1])
redis.call('ZREM', KEYS[4], ARGV[1])
return 1
