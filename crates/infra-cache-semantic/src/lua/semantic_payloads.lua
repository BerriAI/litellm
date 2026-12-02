-- semantic cache payloads of the given entries.
-- KEYS: payloads hash; ARGV: ids. Reply: array of payload bytes, nil for a missing entry.
return redis.call('HMGET', KEYS[1], unpack(ARGV))
