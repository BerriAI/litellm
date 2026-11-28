if redis.call('EXISTS', KEYS[1]) == 0 then
  return false
end
local ofp = redis.call('HGET', KEYS[1], 'ofp')
local org = redis.call('HGET', KEYS[1], 'org')
redis.call('DEL', KEYS[1], KEYS[2], KEYS[3], KEYS[4], KEYS[5])
redis.call('SET', KEYS[6], '1', 'PX', ARGV[1])
return {ofp, org}
