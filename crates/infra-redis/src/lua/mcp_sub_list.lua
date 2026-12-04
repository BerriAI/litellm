if redis.call('EXISTS', KEYS[1]) == 0 then
  return {}
end
return redis.call('SMEMBERS', KEYS[2])
