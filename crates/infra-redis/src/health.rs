//! Shared deployment health on Redis (design §8.3; plan Task 15): [`HealthStore`] over
//! hash-tagged keys `hs:{deployment:<id>}:{state,stats,fail}`, `probe:{deployment:<id>}` and
//! `aff:{group:<id>}:<digest>`.
//!
//! Lua only holds state atomically (counters of the current minute, compare-and-set of a
//! state, the probe right). Every decision is domain's: `should_cooldown`, `cooldown_scope` and
//! `transition` run here, on values the scripts return. A scope is one `(deployment, captured
//! model [, organization])` breaker; all its keys share the deployment's slot.
//!
//! The upstream-pressure counter `hs:{deployment:<id>}:fail` is the limiter's windowed counter
//! (`limiter::keys::pressure_key`), written with the limiter's own script (D39, P-11).
//!
//! Times are Redis `TIME`, so instances with skewed clocks agree on when a cooldown ends.

use std::str::FromStr;
use std::time::Duration;

use futures_util::future::{BoxFuture, join_all, try_join};
use litellm_domain::ids::{DeploymentId, ModelGroupId, OrgId};
use litellm_domain::router::affinity::AffinityKey;
use litellm_domain::router::cooldown::{
    CooldownInput, CooldownScope, MinuteStats, cooldown_scope, should_cooldown,
};
use litellm_domain::router::health::{HealthEvent, HealthState, transition};
use litellm_ports::health::{
    BreakerScope, CooldownOpened, FailureSample, HealthError, HealthKey, HealthReport, HealthStore,
    MinuteUsage, ProbeResult, affinity_digest_hex,
};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::limiter::keys::pressure_key;
use crate::limiter::scripts::{SCOPE_ADMIT_LUA, counter_call};
use crate::script::Script;

/// Compare-and-set rounds before an update gives up (each round re-reads what changed).
const CAS_ATTEMPTS: usize = 4;
/// How long a stored state outlives its cooldown, so an idle deployment still gets its probe.
const STATE_GRACE_MS: u64 = 3_600_000;
/// Largest count one report may add: sums of a minute stay exact Lua doubles (below 2^53).
const MAX_COUNT: u64 = 1 << 40;
/// Largest instant or duration stored: also the limit of exact Lua doubles.
const LUA_EXACT: u64 = 1 << 53;

/// [`HealthStore`] on Redis.
pub struct RedisHealthStore {
    client: RedisClient,
    keys: KeySpace,
    counts: Script,
    read: Script,
    usage: Script,
    cas: Script,
    pressure: Script,
    affinity_get: Script,
    affinity_set: Script,
}

impl RedisHealthStore {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisHealthStore {
        RedisHealthStore {
            client,
            keys,
            counts: Script::new(include_str!("lua/health_report.lua")),
            read: Script::new(include_str!("lua/health_read.lua")),
            usage: Script::new(include_str!("lua/health_usage.lua")),
            cas: Script::new(include_str!("lua/health_cas.lua")),
            pressure: Script::new(SCOPE_ADMIT_LUA),
            affinity_get: Script::new(include_str!("lua/health_aff_get.lua")),
            affinity_set: Script::new(include_str!("lua/health_aff_set.lua")),
        }
    }

    async fn eval(
        &self,
        script: &Script,
        keys: &[String],
        args: &[Vec<u8>],
    ) -> Result<Value, HealthError> {
        self.client
            .eval(script, keys, args)
            .await
            .map_err(health_error)
    }

    fn scope(
        &self,
        deployment: DeploymentId,
        captured_digest: Option<&str>,
        org: Option<OrgId>,
    ) -> Scope {
        let id = deployment.to_string();
        let org = org.map(|org| org.to_string());
        let suffix: Vec<&str> = captured_digest
            .into_iter()
            .flat_map(|digest| ["cap", digest])
            .chain(org.as_deref().into_iter().flat_map(|org| ["org", org]))
            .collect();
        let with = |head: &'static str| -> Vec<&str> {
            std::iter::once(head)
                .chain(suffix.iter().copied())
                .collect()
        };
        Scope {
            state: self.keys.scoped("hs", "deployment", &id, &with("state")),
            stats: self.keys.scoped("hs", "deployment", &id, &with("stats")),
            probe: self.keys.scoped("probe", "deployment", &id, &suffix),
        }
    }

    /// The deployment-wide scope of `key` followed by its organization's scope, if it has one.
    fn scopes(&self, key: &HealthKey) -> Vec<Scope> {
        let digest = key.captured_digest();
        std::iter::once(None)
            .chain(key.org.map(Some))
            .map(|org| self.scope(key.deployment, digest.as_deref(), org))
            .collect()
    }

    async fn read(&self, scopes: &[&Scope]) -> Result<Read, HealthError> {
        let keys: Vec<String> = scopes
            .iter()
            .flat_map(|scope| [scope.state.clone(), scope.probe.clone()])
            .collect();
        let reply = ints(&self.eval(&self.read, &keys, &[]).await?)?;
        let (now, rest) = reply.split_first().ok_or(HealthError::Corrupt)?;
        let (chunks, remainder) = rest.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(HealthError::Corrupt);
        }
        let scopes = chunks
            .iter()
            .map(|&[state, until, cooldown, probe]| {
                Ok((Stored::decode(state, until, cooldown)?, probe == 1))
            })
            .collect::<Result<Vec<_>, HealthError>>()?;
        Ok(Read {
            now_ms: count(*now)?,
            scopes,
        })
    }

    /// Moves each scope from the first to the second state of its pair, all or none. With
    /// `probe_ttl` the scopes' probe rights are taken in the same step.
    async fn cas(
        &self,
        scopes: &[&Scope],
        moves: &[(Stored, Stored)],
        probe_ttl: Option<Duration>,
        now_ms: u64,
    ) -> Result<Cas, HealthError> {
        let keys: Vec<String> = scopes
            .iter()
            .map(|scope| scope.state.clone())
            .chain(scopes.iter().map(|scope| scope.probe.clone()))
            .collect();
        let state_ttl = moves
            .iter()
            .map(|(_, to)| to.ttl_ms(now_ms))
            .max()
            .unwrap_or(STATE_GRACE_MS);
        let probe_ttl_ms = probe_ttl.map_or(0, |ttl| duration_ms(ttl).max(1));
        let args: Vec<Vec<u8>> = [probe_ttl_ms, state_ttl]
            .into_iter()
            .map(arg)
            .chain(moves.iter().flat_map(|(from, to)| {
                let (from_state, from_until) = from.encode();
                let (to_state, to_until) = to.encode();
                [
                    arg(from_state),
                    arg(from_until),
                    arg(to_state),
                    arg(to_until),
                    arg(to.cooldown_ms.min(LUA_EXACT)),
                ]
            }))
            .collect();
        let reply = ints(&self.eval(&self.cas, &keys, &args).await?)?;
        match reply.as_slice() {
            [1, _] => Ok(Cas::Applied),
            [0, _, rest @ ..] => {
                let (chunks, remainder) = rest.as_chunks::<3>();
                if !remainder.is_empty() {
                    return Err(HealthError::Corrupt);
                }
                let current = chunks
                    .iter()
                    .map(|&[state, until, cooldown]| Stored::decode(state, until, cooldown))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Cas::Differs { current })
            }
            _ => Err(HealthError::Corrupt),
        }
    }

    /// Applies `event` to one scope through domain `transition`, starting from the state
    /// `guess` and following the stored state when it differs. An event the state machine
    /// rejects (a stale failure while probing, a result for a scope that is not probing) is
    /// dropped. The result is the end of the cooldown this call opened, when its own update moved
    /// the scope from healthy to cooling down.
    async fn apply(
        &self,
        scope: &Scope,
        event: HealthEvent,
        guess: Stored,
        now_ms: u64,
    ) -> Result<Option<u64>, HealthError> {
        let mut from = guess;
        for _ in 0..CAS_ATTEMPTS {
            let to = match transition(&from.state, &event) {
                Ok(state) => Stored {
                    state,
                    cooldown_ms: event_cooldown(&event).unwrap_or(from.cooldown_ms),
                },
                Err(error) => {
                    tracing::debug!(%error, "health event dropped");
                    return Ok(None);
                }
            };
            match self.cas(&[scope], &[(from, to)], None, now_ms).await? {
                Cas::Applied => return Ok(opened_until(from.state, to.state)),
                Cas::Differs { current } => {
                    from = current.first().copied().ok_or(HealthError::Corrupt)?;
                }
            }
        }
        Err(HealthError::Contended)
    }

    /// The current minute's counts of the whole deployment of `key` (every captured model and
    /// organization); one script per key, as the keys of two deployments do not share a slot.
    async fn usage_of(&self, key: &HealthKey) -> Result<MinuteUsage, HealthError> {
        let stats = [self.scope(key.deployment, None, None).stats];
        match ints(&self.eval(&self.usage, &stats, &[]).await?)?.as_slice() {
            [requests, tokens] => Ok(MinuteUsage {
                requests: count(*requests)?,
                tokens: count(*tokens)?,
            }),
            _ => Err(HealthError::Corrupt),
        }
    }

    async fn state_of(&self, key: &HealthKey) -> Result<HealthState, HealthError> {
        let scopes = self.scopes(key);
        let refs: Vec<&Scope> = scopes.iter().collect();
        let read = self.read(&refs).await?;
        let mut merged = HealthState::Healthy;
        for (scope, (stored, probe_held)) in scopes.iter().zip(&read.scopes) {
            let state = if stored.state == HealthState::Probing && !probe_held {
                self.expire_probe(scope, *stored, read.now_ms).await?
            } else {
                stored.state
            };
            merged = merged.most_restrictive(state);
        }
        Ok(merged)
    }

    /// A probing scope whose probe right lapsed without a result goes back to cooling down.
    async fn expire_probe(
        &self,
        scope: &Scope,
        stored: Stored,
        now_ms: u64,
    ) -> Result<HealthState, HealthError> {
        let event = HealthEvent::ProbeExpired {
            now_ms,
            cooldown_ms: stored.cooldown_ms,
        };
        let Ok(state) = transition(&stored.state, &event) else {
            return Ok(stored.state);
        };
        let to = Stored {
            state,
            cooldown_ms: stored.cooldown_ms,
        };
        match self.cas(&[scope], &[(stored, to)], None, now_ms).await? {
            Cas::Applied => Ok(state),
            Cas::Differs { current } => current
                .first()
                .map(|now| now.state)
                .ok_or(HealthError::Corrupt),
        }
    }

    async fn probe(&self, key: &HealthKey, ttl: Duration) -> Result<bool, HealthError> {
        let scopes = self.scopes(key);
        let refs: Vec<&Scope> = scopes.iter().collect();
        let read = self.read(&refs).await?;
        let mut due = Vec::new();
        for (scope, (stored, _)) in scopes.iter().zip(&read.scopes) {
            if stored.state == HealthState::Healthy {
                continue;
            }
            let event = HealthEvent::ProbeGranted {
                now_ms: read.now_ms,
            };
            let Ok(state) = transition(&stored.state, &event) else {
                return Ok(false);
            };
            let to = Stored {
                state,
                cooldown_ms: stored.cooldown_ms,
            };
            due.push((scope, (*stored, to)));
        }
        if due.is_empty() {
            return Ok(false);
        }
        let (due_scopes, moves): (Vec<&Scope>, Vec<(Stored, Stored)>) = due.into_iter().unzip();
        let cas = self
            .cas(&due_scopes, &moves, Some(ttl), read.now_ms)
            .await?;
        Ok(cas == Cas::Applied)
    }

    async fn report_one(&self, report: &HealthReport) -> Result<Vec<CooldownOpened>, HealthError> {
        check_count(report.delta.requests)?;
        check_count(report.delta.failures)?;
        check_count(report.tokens)?;
        let digest = report.key.captured_digest();
        let total = self.scope(report.key.deployment, digest.as_deref(), None);
        let org = report
            .key
            .org
            .map(|org| self.scope(report.key.deployment, digest.as_deref(), Some(org)));
        let deployment = digest
            .is_some()
            .then(|| self.scope(report.key.deployment, None, None));
        let (counts, ()) = try_join(
            self.add_counts(
                &total,
                org.as_ref(),
                deployment.as_ref(),
                report.delta,
                report.tokens,
            ),
            self.write_pressure(report.key.deployment, report.delta.failures),
        )
        .await?;
        if let Some(probe) = report.probe {
            let event = match probe {
                ProbeResult::Succeeded => HealthEvent::ProbeSucceeded,
                ProbeResult::Failed { cooldown_ms } => HealthEvent::ProbeFailed {
                    now_ms: counts.now_ms,
                    cooldown_ms,
                },
            };
            let scopes = std::iter::once(&total).chain(org.as_ref());
            return join_all(
                scopes.map(|scope| self.apply(scope, event, Stored::PROBING, counts.now_ms)),
            )
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .map(|_| Vec::new());
        }
        let Some(cooldown_ms) = trip_cooldown_ms(&report.failures, counts.total) else {
            return Ok(Vec::new());
        };
        let (scope, breaker) = match (
            &org,
            report.key.org,
            cooldown_scope(counts.org.failures, counts.total.failures),
        ) {
            (Some(org_scope), Some(org_id), CooldownScope::OrgOnly) => {
                (org_scope, BreakerScope::Org(org_id))
            }
            _ => (&total, BreakerScope::Total),
        };
        let trip = HealthEvent::Trip {
            now_ms: counts.now_ms,
            cooldown_ms,
        };
        let until = self
            .apply(scope, trip, Stored::HEALTHY, counts.now_ms)
            .await?;
        Ok(until
            .map(|until_ms| CooldownOpened {
                key: report.key.clone(),
                scope: breaker,
                until_ms,
            })
            .into_iter()
            .collect())
    }

    async fn add_counts(
        &self,
        total: &Scope,
        org: Option<&Scope>,
        deployment: Option<&Scope>,
        delta: MinuteStats,
        tokens: u64,
    ) -> Result<Counts, HealthError> {
        let keys: Vec<String> = std::iter::once(total)
            .chain(org)
            .chain(deployment)
            .map(|scope| scope.stats.clone())
            .collect();
        let args = [arg(delta.requests), arg(delta.failures), arg(tokens)];
        let reply = ints(&self.eval(&self.counts, &keys, &args).await?)?;
        let (now, rest) = reply.split_first().ok_or(HealthError::Corrupt)?;
        let stats = |at: usize| -> Result<MinuteStats, HealthError> {
            let pair = rest.get(at..at + 2).ok_or(HealthError::Corrupt)?;
            match *pair {
                [requests, failures] => Ok(MinuteStats {
                    requests: count(requests)?,
                    failures: count(failures)?,
                }),
                _ => Err(HealthError::Corrupt),
            }
        };
        Ok(Counts {
            now_ms: count(*now)?,
            total: stats(0)?,
            org: if org.is_some() {
                stats(2)?
            } else {
                MinuteStats {
                    requests: 0,
                    failures: 0,
                }
            },
        })
    }

    /// Adds the failures to the limiter's windowed counter of the deployment (D39).
    async fn write_pressure(
        &self,
        deployment: DeploymentId,
        failures: u64,
    ) -> Result<(), HealthError> {
        if failures == 0 {
            return Ok(());
        }
        let call = counter_call(pressure_key(&self.keys, deployment), None, failures, false);
        self.eval(&self.pressure, &call.keys, &call.args)
            .await
            .map(drop)
    }

    fn affinity_key(&self, key: &AffinityKey, group: ModelGroupId) -> String {
        self.keys.scoped(
            "aff",
            "group",
            &group.to_string(),
            &[&affinity_digest_hex(key)],
        )
    }
}

impl HealthStore for RedisHealthStore {
    fn snapshot<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<HealthState>, HealthError>> {
        Box::pin(async move {
            join_all(keys.iter().map(|key| self.state_of(key)))
                .await
                .into_iter()
                .collect()
        })
    }

    fn report<'a>(
        &'a self,
        batch: &'a [HealthReport],
    ) -> BoxFuture<'a, Result<Vec<CooldownOpened>, HealthError>> {
        Box::pin(async move {
            let reported = join_all(batch.iter().map(|report| self.report_one(report)))
                .await
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
            Ok(reported.into_iter().flatten().collect())
        })
    }

    fn usage<'a>(
        &'a self,
        keys: &'a [HealthKey],
    ) -> BoxFuture<'a, Result<Vec<MinuteUsage>, HealthError>> {
        Box::pin(async move {
            join_all(keys.iter().map(|key| self.usage_of(key)))
                .await
                .into_iter()
                .collect()
        })
    }

    fn try_probe<'a>(
        &'a self,
        k: &'a HealthKey,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<bool, HealthError>> {
        Box::pin(self.probe(k, ttl))
    }

    fn affinity_get<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
    ) -> BoxFuture<'a, Result<Option<DeploymentId>, HealthError>> {
        Box::pin(async move {
            let keys = [self.affinity_key(key, group)];
            match self.eval(&self.affinity_get, &keys, &[]).await? {
                Value::Nil => Ok(None),
                Value::BulkString(raw) => std::str::from_utf8(&raw)
                    .ok()
                    .and_then(|text| DeploymentId::from_str(text).ok())
                    .map(Some)
                    .ok_or(HealthError::Corrupt),
                _ => Err(HealthError::Corrupt),
            }
        })
    }

    fn affinity_set<'a>(
        &'a self,
        key: &'a AffinityKey,
        group: ModelGroupId,
        deployment: DeploymentId,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), HealthError>> {
        Box::pin(async move {
            let keys = [self.affinity_key(key, group)];
            let args = [
                deployment.to_string().into_bytes(),
                arg(duration_ms(ttl).max(1)),
            ];
            self.eval(&self.affinity_set, &keys, &args).await.map(drop)
        })
    }
}

/// The keys of one breaker scope.
struct Scope {
    state: String,
    stats: String,
    probe: String,
}

struct Read {
    now_ms: u64,
    scopes: Vec<(Stored, bool)>,
}

struct Counts {
    now_ms: u64,
    total: MinuteStats,
    org: MinuteStats,
}

#[derive(Debug, PartialEq, Eq)]
enum Cas {
    Applied,
    Differs { current: Vec<Stored> },
}

/// A scope's state as stored: the state and the cooldown length that a later `ProbeExpired`
/// reuses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Stored {
    state: HealthState,
    cooldown_ms: u64,
}

impl Stored {
    const HEALTHY: Stored = Stored {
        state: HealthState::Healthy,
        cooldown_ms: 0,
    };
    const PROBING: Stored = Stored {
        state: HealthState::Probing,
        cooldown_ms: 0,
    };

    /// `(state code, until ms)`; a cooldown end beyond exact Lua doubles is stored as the
    /// largest exact one, which is still "never" in practice.
    fn encode(&self) -> (u8, u64) {
        match self.state {
            HealthState::Healthy => (0, 0),
            HealthState::CoolingDown { until_ms } => (1, until_ms.min(LUA_EXACT)),
            HealthState::Probing => (2, 0),
        }
    }

    fn decode(state: i64, until: i64, cooldown: i64) -> Result<Stored, HealthError> {
        let state = match state {
            0 => HealthState::Healthy,
            1 => HealthState::CoolingDown {
                until_ms: count(until)?,
            },
            2 => HealthState::Probing,
            _ => return Err(HealthError::Corrupt),
        };
        Ok(Stored {
            state,
            cooldown_ms: count(cooldown)?,
        })
    }

    fn ttl_ms(&self, now_ms: u64) -> u64 {
        match self.state {
            HealthState::CoolingDown { until_ms } => until_ms
                .min(LUA_EXACT)
                .saturating_sub(now_ms)
                .saturating_add(STATE_GRACE_MS),
            _ => self
                .cooldown_ms
                .min(LUA_EXACT)
                .saturating_add(STATE_GRACE_MS),
        }
    }
}

/// The longest cooldown among the samples that trip the breaker with the minute's counters.
fn trip_cooldown_ms(failures: &[FailureSample], minute: MinuteStats) -> Option<u64> {
    failures
        .iter()
        .filter(|sample| {
            should_cooldown(&CooldownInput {
                status: sample.status,
                class: sample.class,
                single: sample.single,
                lone: sample.lone,
                allowed_fails: sample.allowed_fails,
                minute,
            })
        })
        .map(|sample| sample.cooldown_ms)
        .max()
}

/// The end of the cooldown when a state change is a breaker opening, not the extension of one.
fn opened_until(from: HealthState, to: HealthState) -> Option<u64> {
    match (from, to) {
        (HealthState::Healthy, HealthState::CoolingDown { until_ms }) => Some(until_ms),
        _ => None,
    }
}

fn event_cooldown(event: &HealthEvent) -> Option<u64> {
    match *event {
        HealthEvent::Trip { cooldown_ms, .. }
        | HealthEvent::ProbeFailed { cooldown_ms, .. }
        | HealthEvent::ProbeExpired { cooldown_ms, .. } => Some(cooldown_ms),
        HealthEvent::ProbeGranted { .. } | HealthEvent::ProbeSucceeded => None,
    }
}

fn check_count(count: u64) -> Result<(), HealthError> {
    if count > MAX_COUNT {
        return Err(HealthError::CountOutOfRange(count));
    }
    Ok(())
}

fn arg(value: impl ToString) -> Vec<u8> {
    value.to_string().into_bytes()
}

fn duration_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

fn count(value: i64) -> Result<u64, HealthError> {
    u64::try_from(value).map_err(|_| HealthError::Corrupt)
}

fn ints(reply: &Value) -> Result<Vec<i64>, HealthError> {
    let Value::Array(items) = reply else {
        return Err(HealthError::Corrupt);
    };
    items
        .iter()
        .map(|item| match item {
            Value::Int(value) => Ok(*value),
            _ => Err(HealthError::Corrupt),
        })
        .collect()
}

fn health_error(error: RedisError) -> HealthError {
    match error {
        RedisError::Down => HealthError::Unavailable,
        RedisError::Timeout => HealthError::Timeout,
        other => HealthError::Backend(other.to_string()),
    }
}
