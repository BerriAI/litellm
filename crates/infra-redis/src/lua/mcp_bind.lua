if ARGV[1] == 'add' then
  if redis.call('EXISTS', KEYS[1]) == 0 then
    return false
  end
  redis.call('SADD', KEYS[2], ARGV[2])
  redis.call('PEXPIRE', KEYS[2], ARGV[3])
  return 1
end
return redis.call('SISMEMBER', KEYS[2], ARGV[2])
