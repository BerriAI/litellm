if ARGV[1] == 'get' then
  return redis.call('HGET', KEYS[1], 'init')
end
if redis.call('EXISTS', KEYS[1]) == 0 then
  return false
end
redis.call('HSET', KEYS[1], 'init', ARGV[2])
return 1
