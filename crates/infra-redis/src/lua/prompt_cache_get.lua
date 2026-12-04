-- prompt_cache_get: the stored observation of each fingerprint, nil where there is none.
-- KEYS: one observation key per fingerprint (one slot). Reply: array of bulk string | false.
local found = {}
for i = 1, #KEYS do
  found[i] = redis.call('GET', KEYS[i])
end
return found
