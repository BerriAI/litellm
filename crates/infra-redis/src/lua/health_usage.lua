-- health_usage: the requests and tokens counted in the current UTC minute for the given stats
-- key; a stored minute that is not the current one counts as zero.
--
-- KEYS: stats.
-- Reply: {requests, tokens}.
local MINUTE_MS = 60000
local t = redis.call('TIME')
local minute = math.floor((tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)) / MINUTE_MS)
local h = redis.call('HMGET', KEYS[1], 'm', 'req', 'tok')
if tonumber(h[1]) == minute then
  return {tonumber(h[2]) or 0, tonumber(h[3]) or 0}
end
return {0, 0}
