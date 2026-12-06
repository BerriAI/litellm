-- cache fence check: whether a namespace flush or a delete fenced a key.
-- KEYS: team fence, key fence (one hash tag). Reply: the number of fences set (0, 1 or 2).
return redis.call('EXISTS', KEYS[1], KEYS[2])
