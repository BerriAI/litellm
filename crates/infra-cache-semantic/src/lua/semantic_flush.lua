-- semantic cache flush: removes the keys of one team, a bounded slice per call, and counts the
-- entries (the fields of the vector hashes) that went with them.
-- KEYS: an anchor key sharing the hash tag of the team (never touched).
-- ARGV: cursor, glob of the team's keys, SCAN count, most SCAN steps this call.
-- Reply: {next cursor, entries removed}. A next cursor of '0' means the team is done.
local cursor = ARGV[1]
local removed = 0
local steps = tonumber(ARGV[4])
repeat
  local reply = redis.call('SCAN', cursor, 'MATCH', ARGV[2], 'COUNT', ARGV[3])
  cursor = reply[1]
  for _, key in ipairs(reply[2]) do
    if string.sub(key, -2) == ':v' then
      removed = removed + redis.call('HLEN', key)
    end
    redis.call('UNLINK', key)
  end
  steps = steps - 1
until cursor == '0' or steps <= 0
return {cursor, removed}
