if redis.call('EXISTS', KEYS[1]) == 0 then
  return false
end
local epoch = redis.call('HINCRBY', KEYS[1], 'se', 1)
local previous = redis.call('HGET', KEYS[1], 'so')
redis.call('HSET', KEYS[1], 'so', ARGV[1])
return {epoch, previous or ''}
