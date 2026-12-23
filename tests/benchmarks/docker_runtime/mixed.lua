-- 80% small (~300B), 15% medium (~20KB), 5% large (~400KB) bodies, deterministic rotation
local function body(n)
  return '{"model":"mock","messages":[{"role":"user","content":"' .. string.rep("lorem ipsum ", n) .. '"}]}'
end
local small, medium, large = body(20), body(1700), body(33000)
local i = 0
wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"
wrk.headers["Authorization"] = "Bearer " .. os.getenv("BENCH_KEY")
request = function()
  i = i + 1
  local m = i % 20
  local b = small
  if m == 0 then b = large elseif m <= 3 then b = medium end
  return wrk.format(nil, "/v1/chat/completions", nil, b)
end
done = function(summary, latency, requests)
  io.write(string.format("JSON {\"requests\":%d,\"duration_s\":%.3f,\"errors\":%d,\"p50_ms\":%.2f,\"p99_ms\":%.2f}\n",
    summary.requests, summary.duration/1e6, summary.errors.status + summary.errors.connect + summary.errors.read + summary.errors.write + summary.errors.timeout,
    latency:percentile(50)/1000, latency:percentile(99)/1000))
end
