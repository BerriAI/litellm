local t = redis.call('TIME')
local now_ms = t[1] * 1000 + math.floor(t[2] / 1000)
local all = redis.call('HGETALL', KEYS[1])
if #all == 0 then
  return {}
end
local rec = {}
for i = 1, #all, 2 do
  if all[i] ~= 'init' then
    rec[#rec + 1] = all[i]
    rec[#rec + 1] = all[i + 1]
  end
end
local leases = redis.call('ZRANGEBYSCORE', KEYS[2], '(' .. string.format('%d', now_ms), '+inf')
return {rec, leases}
