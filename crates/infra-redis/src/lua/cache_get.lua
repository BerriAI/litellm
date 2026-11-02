-- cache get: the stored entry bytes of one cache key, or nil.
-- KEYS: entry. Reply: bulk string | nil.
return redis.call('GET', KEYS[1])
