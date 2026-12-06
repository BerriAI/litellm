-- cache put of a buffered write: stores the entry bytes with a lifetime unless a fence of its
-- team (a namespace flush) or of its key (a delete) was set since the write was buffered.
-- KEYS: entry, team fence, key fence (one hash tag); ARGV: bytes, ttl ms.
-- Reply: 1 stored, 0 refused by a fence.
if redis.call('EXISTS', KEYS[2], KEYS[3]) > 0 then
  return 0
end
redis.call('SET', KEYS[1], ARGV[1], 'PX', tonumber(ARGV[2]))
return 1
