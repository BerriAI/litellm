-- cache delete: removes the entry of one cache key.
-- KEYS: entry. Reply: entries removed.
return redis.call('DEL', KEYS[1])
