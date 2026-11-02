//! Redis rate limits and concurrency permits (design §8.2, appendix A.3.3.1; plan Task 17, D12,
//! D13, D34, D39): one `scope_admit` per scope, all scopes in parallel, a parallel
//! `scope_compensate` for the admitted scopes when any scope rejects.

pub mod keys;
pub mod scripts;

use std::time::Duration;

use futures_util::future::join_all;
use litellm_domain::ids::{DeploymentId, OrgId};
use litellm_domain::limits::LimitScope;
use litellm_domain::ratelimit::{LimitCheck, WindowSpec};
use litellm_ports::limits::{
    AdmitOutcome, AdmitRequest, AuthFailureScope, ConcurrencyLimiter, LimiterError, RateLimiter,
    ScopeGrant,
};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;
use keys::{ScopeKeys, auth_failure_key, iterations_key, pressure_key};
use scripts::{AdmitMode, PermitOp, ScopeOutcome, ScriptCall, Scripts};

/// How long an agent session's iteration count lives after its last iteration.
const ITERATION_TTL: Duration = Duration::from_secs(24 * 60 * 60);

/// [`RateLimiter`] and [`ConcurrencyLimiter`] on Redis.
pub struct RedisLimiter {
    client: RedisClient,
    keys: KeySpace,
    permit_ttl: Duration,
    scripts: Scripts,
}

impl RedisLimiter {
    /// `permit_ttl` is the lifetime of a new permit (default 30 s; holders renew every ttl/3).
    pub fn new(client: RedisClient, keys: KeySpace, permit_ttl: Duration) -> RedisLimiter {
        RedisLimiter {
            client,
            keys,
            permit_ttl,
            scripts: Scripts::new(),
        }
    }

    async fn eval(&self, script: &Script, call: &ScriptCall) -> Result<Value, LimiterError> {
        self.client
            .eval(script, &call.keys, &call.args)
            .await
            .map_err(limiter_error)
    }

    /// Rolls back `grants` and releases the permit `token` may hold in each `errored` scope, all
    /// in parallel. Every call is attempted; the first failure is returned.
    ///
    /// A scope whose `scope_admit` failed on the client (a timeout, a dropped connection) may
    /// still have run on the server. Its counts cannot be told apart for compensation, so they
    /// inflate that scope's counters only until its windows slide out (rpm/tpm, within two
    /// minutes) or its UTC day ends (tpd); its permit is released here (`ZREM`, idempotent).
    async fn roll_back(
        &self,
        grants: &[ScopeGrant],
        errored: &[&LimitScope],
        token: &str,
    ) -> Result<(), LimiterError> {
        let keys = |scope: &LimitScope| ScopeKeys::new(&self.keys, scope);
        let compensate: Vec<ScriptCall> = grants
            .iter()
            .map(|grant| scripts::compensate_call(&keys(&grant.scope), grant, token))
            .collect();
        let release: Vec<ScriptCall> = errored
            .iter()
            .map(|scope| scripts::permit_call(&keys(scope), token, PermitOp::Release))
            .collect();
        let calls = compensate
            .iter()
            .map(|call| (&self.scripts.compensate, call))
            .chain(release.iter().map(|call| (&self.scripts.permit, call)));
        join_all(calls.map(|(script, call)| self.eval(script, call)))
            .await
            .into_iter()
            .try_for_each(|reply| reply.map(drop))
    }

    /// Redis `TIME` in Unix milliseconds.
    async fn redis_now_ms(&self) -> Result<u64, LimiterError> {
        let call = ScriptCall {
            keys: Vec::new(),
            args: Vec::new(),
        };
        let reply = self.eval(&self.scripts.now, &call).await?;
        scripts::int(&reply)
    }

    async fn permits(
        &self,
        scopes: &[LimitScope],
        token: &str,
        op: PermitOp,
    ) -> Result<u64, LimiterError> {
        let calls: Vec<ScriptCall> = scopes
            .iter()
            .map(|scope| scripts::permit_call(&ScopeKeys::new(&self.keys, scope), token, op))
            .collect();
        let mut touched = 0;
        for reply in join_all(
            calls
                .iter()
                .map(|call| self.eval(&self.scripts.permit, call)),
        )
        .await
        {
            touched += scripts::int(&reply?)?;
        }
        Ok(touched)
    }
}

fn limiter_error(error: RedisError) -> LimiterError {
    match error {
        RedisError::Down => LimiterError::Unavailable,
        RedisError::Timeout => LimiterError::Timeout,
        other => LimiterError::Command(other.to_string()),
    }
}

/// This instance's clock in Unix milliseconds; it only picks the candidate `tpd` keys of an
/// admission, whose script then chooses among them by Redis `TIME`. Nothing is judged by it.
fn local_now_ms() -> Result<u64, LimiterError> {
    u64::try_from(jiff::Timestamp::now().as_millisecond())
        .map_err(|_| LimiterError::Command("the local clock is before 1970".to_owned()))
}

impl RateLimiter for RedisLimiter {
    async fn admit(&self, r: &AdmitRequest) -> Result<AdmitOutcome, LimiterError> {
        let mode = AdmitMode {
            token: &r.request_token,
            precheck: r.precheck_only,
            upstream_pressure: r.upstream_pressure,
            permit_ttl: self.permit_ttl,
            local_now_ms: local_now_ms()?,
        };
        let mut calls = Vec::with_capacity(r.scopes.len());
        for req in &r.scopes {
            let keys = ScopeKeys::new(&self.keys, &req.scope);
            let call = scripts::admit_call(&keys, req, &mode)?;
            calls.push((req, call));
        }
        let replies = join_all(
            calls
                .iter()
                .map(|(_, call)| self.eval(&self.scripts.admit, call)),
        )
        .await;

        let mut admitted = Vec::new();
        let mut errored = Vec::new();
        let mut rejection = None;
        let mut failure = None;
        for ((req, _), reply) in calls.into_iter().zip(replies) {
            match reply.and_then(|value| scripts::outcome(req, &value)) {
                Ok(ScopeOutcome::Admitted(grant)) => admitted.push(*grant),
                Ok(ScopeOutcome::Rejected(rejected)) => {
                    rejection.get_or_insert((req.scope.clone(), rejected));
                }
                Err(error) => {
                    if req.take_permit {
                        errored.push(&req.scope);
                    }
                    failure.get_or_insert(error);
                }
            }
        }
        let rolled_back = (failure.is_some() || rejection.is_some()) && !r.precheck_only;
        let compensated = !rolled_back
            || self
                .roll_back(&admitted, &errored, &r.request_token)
                .await
                .is_ok();
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(match rejection {
            Some((scope, rejected)) => rejected.into_outcome(scope, compensated),
            None => AdmitOutcome::Admitted(admitted),
        })
    }

    async fn compensate(&self, grants: &[ScopeGrant], token: &str) -> Result<(), LimiterError> {
        self.roll_back(grants, &[], token).await
    }

    async fn settle(&self, grants: &[ScopeGrant], actual_tokens: u64) -> Result<(), LimiterError> {
        if grants.is_empty() {
            return Ok(());
        }
        // The window and day a reservation is settled against are judged by Redis `TIME`, as at
        // admission (D-W2), never by this instance's clock.
        let now = self.redis_now_ms().await?;
        let now_window = now / WindowSpec::MINUTE.length_ms;
        let today = scripts::day_of(now / WindowSpec::DAY.length_ms)?;
        let mut calls = Vec::with_capacity(grants.len());
        for grant in grants {
            let keys = ScopeKeys::new(&self.keys, &grant.scope);
            calls.extend(scripts::settle_call(
                &keys,
                grant,
                actual_tokens,
                now_window,
                today,
            )?);
        }
        join_all(
            calls
                .iter()
                .map(|call| self.eval(&self.scripts.settle, call)),
        )
        .await
        .into_iter()
        .try_for_each(|reply| reply.map(drop))
    }

    async fn hit_counter(
        &self,
        scope: &AuthFailureScope,
        limit: u64,
    ) -> Result<LimitCheck, LimiterError> {
        let call =
            scripts::counter_call(auth_failure_key(&self.keys, scope), Some(limit), 1, false);
        let reply = self.eval(&self.scripts.admit, &call).await?;
        scripts::counter_check(limit, &reply)
    }

    async fn incr_iterations(
        &self,
        org: OrgId,
        session: &str,
        max: u64,
    ) -> Result<LimitCheck, LimiterError> {
        let call =
            scripts::iterations_call(iterations_key(&self.keys, org, session), max, ITERATION_TTL);
        let reply = self.eval(&self.scripts.iterations, &call).await?;
        scripts::iterations_check(max, &reply)
    }

    async fn upstream_pressure(&self, deployment: DeploymentId) -> Result<bool, LimiterError> {
        let call = scripts::counter_call(pressure_key(&self.keys, deployment), None, 0, true);
        let reply = self.eval(&self.scripts.admit, &call).await?;
        scripts::under_pressure(&reply)
    }
}

impl ConcurrencyLimiter for RedisLimiter {
    fn permit_ttl(&self) -> Duration {
        self.permit_ttl
    }

    async fn renew(
        &self,
        scopes: &[LimitScope],
        token: &str,
        ttl: Duration,
    ) -> Result<u32, LimiterError> {
        let renewed = self.permits(scopes, token, PermitOp::Renew(ttl)).await?;
        u32::try_from(renewed)
            .map_err(|_| LimiterError::Command("too many permits renewed".to_owned()))
    }

    async fn release(&self, scopes: &[LimitScope], token: &str) -> Result<(), LimiterError> {
        self.permits(scopes, token, PermitOp::Release)
            .await
            .map(drop)
    }
}
