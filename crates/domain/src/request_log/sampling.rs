//! Which requests are logged in detail (design §8.26.4). A failed request is always logged; the
//! one exception is a failed authentication, which a flood of random keys can produce, so its
//! details are rate limited and the rest only count in the rollup. A successful request is
//! sampled at the organization's rate and a kept row carries the inverse rate as its weight.

use std::collections::{HashMap, VecDeque};
use std::net::IpAddr;

use jiff::Timestamp;

use super::outcome::Outcome;

const SECOND_MS: i64 = 1_000;
const MINUTE_MS: i64 = 60_000;
/// Distinct client IPs the limiter tracks; a flood from more addresses than this is judged as
/// over the limit until older entries expire (bounded memory).
const MAX_TRACKED_IPS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleDecision {
    Keep { weight: u32 },
    RollupOnly,
}

/// The detail limit of failed authentications: per instance per second and per client IP per
/// minute (sliding windows).
#[derive(Debug)]
pub struct AuthFailureDetailLimiter {
    per_instance_per_s: usize,
    per_ip_per_min: usize,
    instance: VecDeque<i64>,
    by_ip: HashMap<IpAddr, VecDeque<i64>>,
}

impl AuthFailureDetailLimiter {
    pub fn new(per_instance_per_s: u32, per_ip_per_min: u32) -> AuthFailureDetailLimiter {
        AuthFailureDetailLimiter {
            per_instance_per_s: per_instance_per_s as usize,
            per_ip_per_min: per_ip_per_min as usize,
            instance: VecDeque::new(),
            by_ip: HashMap::new(),
        }
    }

    /// Whether one more detail row of a failed authentication from `ip` may be written at `now`;
    /// a row that is admitted counts against both limits, one that is refused counts against none.
    pub fn admit(&mut self, ip: IpAddr, now: Timestamp) -> bool {
        let at = now.as_millisecond();
        while self.instance.front().is_some_and(|t| *t <= at - SECOND_MS) {
            self.instance.pop_front();
        }
        if self.instance.len() >= self.per_instance_per_s {
            return false;
        }
        if !self.by_ip.contains_key(&ip) && self.by_ip.len() >= MAX_TRACKED_IPS {
            self.by_ip
                .retain(|_, hits| hits.back().is_some_and(|t| *t > at - MINUTE_MS));
            if self.by_ip.len() >= MAX_TRACKED_IPS {
                return false;
            }
        }
        let hits = self.by_ip.entry(ip).or_default();
        while hits.front().is_some_and(|t| *t <= at - MINUTE_MS) {
            hits.pop_front();
        }
        if hits.len() >= self.per_ip_per_min {
            return false;
        }
        hits.push_back(at);
        self.instance.push_back(at);
        true
    }
}

/// The decision for one request. `draw` is a uniform random `u64`; the rate is the share of
/// successful requests kept (zero keeps none, one or more keeps all).
pub fn decide_sample(
    outcome: Outcome,
    success_sample_rate: f64,
    draw: u64,
    auth_detail: &mut AuthFailureDetailLimiter,
    ip: IpAddr,
    now: Timestamp,
) -> SampleDecision {
    match outcome {
        Outcome::Success => {
            if success_sample_rate.is_nan() || success_sample_rate <= 0.0 {
                return SampleDecision::RollupOnly;
            }
            if success_sample_rate >= 1.0 {
                return SampleDecision::Keep { weight: 1 };
            }
            let share = draw as f64 / u64::MAX as f64;
            if share < success_sample_rate {
                let weight = (1.0 / success_sample_rate)
                    .round()
                    .clamp(1.0, f64::from(u32::MAX));
                SampleDecision::Keep {
                    weight: weight as u32,
                }
            } else {
                SampleDecision::RollupOnly
            }
        }
        Outcome::RejectedAuth => {
            if auth_detail.admit(ip, now) {
                SampleDecision::Keep { weight: 1 }
            } else {
                SampleDecision::RollupOnly
            }
        }
        _ => SampleDecision::Keep { weight: 1 },
    }
}
