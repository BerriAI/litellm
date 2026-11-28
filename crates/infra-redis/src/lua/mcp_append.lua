if redis.call('EXISTS', KEYS[1]) == 0 then
  return false
end
local epoch = redis.call('HGET', KEYS[1], 'se')
local id = redis.call('XADD', KEYS[2], 'MAXLEN', '~', ARGV[1], '*', 'e', epoch, 'st', ARGV[3], 'm', ARGV[4], 'p', ARGV[5])
redis.call('PEXPIRE', KEYS[2], ARGV[2])
return {epoch, id, redis.call('HGET', KEYS[1], 'so')}
