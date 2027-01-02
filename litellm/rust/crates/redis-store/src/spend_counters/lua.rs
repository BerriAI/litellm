//! The scripts that hold an in-flight request's cost on a spend counter.
//!
//! A hold is added to the counter it reserves on, and recorded beside it until its request settles:
//! `KEYS[2]` scores each hold's id by the millisecond it expires, and `KEYS[3]` keeps its amount.
//! Only the request that owns a hold renews it. One whose process died expires, and the next hold
//! or renewal on the counter takes its amount back out. `reaped:<amount>` stays behind for a while,
//! so an owner that was only slow learns what was taken and does not give it back twice.

/// Takes every expired hold out of the counter. The records outlive the counter's own TTL, which a
/// plain charge renews without them, so whatever creates a counter again drops them first.
macro_rules! reap {
    () => {
        r"
local retention = 7200000
local function keep(ttl)
    redis.call('PEXPIRE', KEYS[2], tonumber(ttl) + retention)
    redis.call('PEXPIRE', KEYS[3], tonumber(ttl) + retention)
    return redis.call('PEXPIRE', KEYS[1], ttl)
end
local time_reply = redis.call('TIME')
local now = tonumber(time_reply[1]) * 1000 + math.floor(tonumber(time_reply[2]) / 1000)
if redis.call('EXISTS', KEYS[1]) == 0 then
    redis.call('DEL', KEYS[2], KEYS[3])
end
for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', now, 'LIMIT', 0, 100)) do
    local held = tonumber(redis.call('HGET', KEYS[3], id) or '')
    if held then
        local taken = math.max(math.min(held, tonumber(redis.call('GET', KEYS[1]))), 0)
        redis.call('INCRBYFLOAT', KEYS[1], string.format('%.17g', -taken))
        redis.call('HSET', KEYS[3], id, 'reaped:' .. string.format('%.17g', taken))
        redis.call('ZADD', KEYS[2], now + retention, id)
    else
        redis.call('ZREM', KEYS[2], id)
        redis.call('HDEL', KEYS[3], id)
    end
end
"
    };
}

/// Starts the counter over at a spend, which drops the holds recorded on the old one in the same
/// step, so a hold placed right after it is kept. Answers whether it wrote. `ARGV`: the spend, the
/// TTL in seconds, and `1` to leave a counter that exists alone.
pub(super) const START_OVER: &str = r"
if ARGV[3] == '1' and redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
for i = 2, #KEYS do redis.call('DEL', KEYS[i]) end
return 1
";

/// `ARGV`: the hold's id, its amount, the counter's TTL in milliseconds.
pub(super) const HOLD: &str = concat!(
    reap!(),
    r"
local total = redis.call('INCRBYFLOAT', KEYS[1], ARGV[2])
redis.call('ZADD', KEYS[2], now + tonumber(ARGV[3]), ARGV[1])
redis.call('HSET', KEYS[3], ARGV[1], ARGV[2])
keep(ARGV[3])
return total
"
);

/// `ARGV`: the hold's id, the counter's TTL in milliseconds.
pub(super) const RENEW: &str = concat!(
    reap!(),
    r"
if tonumber(redis.call('HGET', KEYS[3], ARGV[1]) or '') then
    redis.call('ZADD', KEYS[2], now + tonumber(ARGV[2]), ARGV[1])
end
return keep(ARGV[2])
"
);

/// `ARGV`: the hold's id, its new amount.
pub(super) const RESIZE: &str = r"
if tonumber(redis.call('HGET', KEYS[3], ARGV[1]) or '') then
    redis.call('HSET', KEYS[3], ARGV[1], ARGV[2])
end
return 1
";

/// Ends a hold, answering what was already taken out of the counter for it. `ARGV`: the hold's id.
pub(super) const CLAIM: &str = r"
local held = redis.call('HGET', KEYS[3], ARGV[1])
if not held then return '0' end
redis.call('ZREM', KEYS[2], ARGV[1])
redis.call('HDEL', KEYS[3], ARGV[1])
return string.match(held, '^reaped:(.*)$') or '0'
";
