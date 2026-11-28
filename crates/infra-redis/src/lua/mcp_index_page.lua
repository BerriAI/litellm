local out = {}
local want = tonumber(ARGV[3])
local offset = 0
while #out / 2 < want do
  local chunk = redis.call('ZRANGEBYSCORE', KEYS[1], ARGV[1], '+inf', 'WITHSCORES', 'LIMIT', offset, want + 16)
  if #chunk == 0 then
    break
  end
  for i = 1, #chunk, 2 do
    local member = chunk[i]
    local score = chunk[i + 1]
    local seen = ARGV[2] ~= '' and score == ARGV[1] and member <= ARGV[2]
    if not seen then
      out[#out + 1] = member
      out[#out + 1] = score
      if #out / 2 >= want then
        break
      end
    end
  end
  offset = offset + #chunk / 2
end
return out
