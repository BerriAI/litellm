use std::{
    iter,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

use litellm_redis_store::{
    Number, Pending,
    rate_limits::{EnqueuedReply, Local, RateLimits},
};
use serde::{Deserialize, Serialize};

use crate::{
    engine::Now,
    failure::{Failure, redis_failure},
};

pub const ENQUEUED_TTL_SECONDS: i64 = 8 * 24 * 60 * 60;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnqueuedScope {
    pub key: String,
    pub value: String,
    pub limit: i64,
    #[serde(default)]
    pub tokens: Option<i64>,
}

impl EnqueuedScope {
    pub fn charge(&self, batch_tokens: i64) -> i64 {
        self.tokens.unwrap_or(batch_tokens)
    }

    fn record_field(&self) -> RecordField {
        match self.key.as_str() {
            PROJECT_MODEL_SCOPE => RecordField::ProjectScopes,
            TEAM_MODEL_SCOPE | MODEL_POOL_SCOPE => RecordField::ModelScopes,
            _ => RecordField::Scopes,
        }
    }

    fn expires_one_by_one(&self) -> bool {
        self.record_field() == RecordField::ModelScopes
    }

    fn member(&self, batch_tokens: i64, reservation_id: &str) -> String {
        format!("{}:{reservation_id}", self.charge(batch_tokens))
    }
}

fn member_charge(member: &str) -> i64 {
    member
        .split_once(':')
        .and_then(|(charge, _)| charge.parse().ok())
        .unwrap_or_default()
}

const PROJECT_MODEL_SCOPE: &str = "project_model";
const TEAM_MODEL_SCOPE: &str = "team_model";
const MODEL_POOL_SCOPE: &str = "model";

#[derive(Clone, Copy, PartialEq, Eq)]
enum RecordField {
    Scopes,
    ProjectScopes,
    ModelScopes,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReservationBackend {
    #[default]
    Redis,
    Memory,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EnqueuedReservation {
    pub tokens: i64,
    pub scopes: Vec<EnqueuedScope>,
    #[serde(default)]
    pub backend: ReservationBackend,
    #[serde(default)]
    pub owner: String,
    #[serde(default)]
    pub reservation_id: String,
    #[serde(default)]
    pub reserved_at_monotonic: Option<f64>,
}

#[derive(Debug, Serialize, Deserialize)]
struct StoredReservation {
    tokens: i64,
    scopes: Vec<EnqueuedScope>,
    #[serde(default)]
    backend: ReservationBackend,
    #[serde(default)]
    owner: String,
    #[serde(default)]
    project_scopes: Vec<EnqueuedScope>,
    #[serde(default)]
    model_scopes: Vec<EnqueuedScope>,
    #[serde(default)]
    reservation_id: String,
}

impl StoredReservation {
    fn of(reservation: &EnqueuedReservation) -> Self {
        let scopes_in = |field: RecordField| -> Vec<EnqueuedScope> {
            reservation
                .scopes
                .iter()
                .filter(|scope| scope.record_field() == field)
                .cloned()
                .collect()
        };
        Self {
            tokens: reservation.tokens,
            scopes: scopes_in(RecordField::Scopes),
            backend: reservation.backend,
            owner: reservation.owner.clone(),
            project_scopes: scopes_in(RecordField::ProjectScopes),
            model_scopes: scopes_in(RecordField::ModelScopes),
            reservation_id: reservation.reservation_id.clone(),
        }
    }

    fn into_reservation(self, reserved_at: f64) -> EnqueuedReservation {
        EnqueuedReservation {
            tokens: self.tokens,
            scopes: self
                .scopes
                .into_iter()
                .chain(self.project_scopes)
                .chain(self.model_scopes)
                .collect(),
            backend: self.backend,
            owner: self.owner,
            reservation_id: self.reservation_id,
            reserved_at_monotonic: Some(reserved_at),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnqueuedOutcome {
    Reservation(EnqueuedReservation),
    OverLimit { scope: EnqueuedScope, enqueued: i64 },
}

static STARTED: LazyLock<Instant> = LazyLock::new(Instant::now);

pub fn process_monotonic() -> Now {
    Arc::new(|| STARTED.elapsed().as_secs_f64())
}

fn counter_key(scope: &EnqueuedScope) -> String {
    format!("batch_enqueued_tokens:{}:{}", scope.key, scope.value)
}

fn reservations_key(scope: &EnqueuedScope) -> String {
    format!(
        "batch_enqueued_reservations:{{{}:{}}}",
        scope.key, scope.value
    )
}

fn reserved_tokens_key(scope: &EnqueuedScope) -> String {
    format!(
        "batch_enqueued_reserved_tokens:{{{}:{}}}",
        scope.key, scope.value
    )
}

fn record_key(batch_id: &str) -> String {
    format!("batch_enqueued_token_reservation:{batch_id}")
}

fn ttl() -> Duration {
    Duration::from_secs(ENQUEUED_TTL_SECONDS.unsigned_abs())
}

pub struct EnqueuedTokens {
    store: Arc<RateLimits>,
    owner: String,
    now: Now,
    monotonic: Now,
}

impl EnqueuedTokens {
    pub fn new(store: Arc<RateLimits>, now: Now, monotonic: Now) -> Self {
        Self {
            store,
            owner: uuid::Uuid::new_v4().simple().to_string(),
            now,
            monotonic,
        }
    }

    fn wall_now(&self) -> f64 {
        (self.now)()
    }

    fn monotonic_now(&self) -> f64 {
        (self.monotonic)()
    }

    pub async fn reserve(&self, tokens: i64, scopes: Vec<EnqueuedScope>) -> EnqueuedOutcome {
        if tokens <= 0 || scopes.is_empty() {
            return EnqueuedOutcome::Reservation(EnqueuedReservation {
                tokens: tokens.max(0),
                scopes,
                backend: ReservationBackend::Redis,
                owner: String::new(),
                reservation_id: String::new(),
                reserved_at_monotonic: Some(self.monotonic_now()),
            });
        }
        let pending = EnqueuedReservation {
            tokens,
            scopes,
            backend: ReservationBackend::Redis,
            owner: String::new(),
            reservation_id: uuid::Uuid::new_v4().simple().to_string(),
            reserved_at_monotonic: Some(self.monotonic_now()),
        };
        if self.store.has_redis() {
            match self.reserve_via_redis(&pending).await {
                Ok(outcome) => return outcome,
                Err(error) => redis_failure!(
                    &error,
                    "Redis enqueued-token reserve failed, falling back to in-memory"
                ),
            }
        }
        self.reserve_in_memory(pending)
    }

    async fn reserve_via_redis(
        &self,
        pending: &EnqueuedReservation,
    ) -> Result<EnqueuedOutcome, Failure> {
        let now = self.wall_now();
        for (index, scope) in pending.scopes.iter().enumerate() {
            let reply = match self.reserve_scope_via_redis(pending, scope, now) {
                Some(reply) => reply.await.map_err(Failure::from),
                None => Err(Failure::raised(
                    "RuntimeError",
                    "no Redis client for the enqueued-token store",
                )),
            };
            let reply: EnqueuedReply = match reply {
                Ok(reply) => reply,
                Err(error) => {
                    self.rollback(pending, &pending.scopes[..index]).await;
                    return Err(error);
                }
            };
            if !reply.reserved {
                self.rollback(pending, &pending.scopes[..index]).await;
                return Ok(EnqueuedOutcome::OverLimit {
                    scope: scope.clone(),
                    enqueued: reply.count,
                });
            }
        }
        Ok(EnqueuedOutcome::Reservation(pending.clone()))
    }

    fn reserve_scope_via_redis(
        &self,
        pending: &EnqueuedReservation,
        scope: &EnqueuedScope,
        now: f64,
    ) -> Option<Pending<EnqueuedReply>> {
        if scope.expires_one_by_one() {
            return self.store.enqueued_reserve_expiring(
                [&reservations_key(scope), &reserved_tokens_key(scope)],
                scope.charge(pending.tokens),
                ENQUEUED_TTL_SECONDS,
                scope.limit,
                now,
                &scope.member(pending.tokens, &pending.reservation_id),
            );
        }
        self.store.enqueued_reserve(
            &counter_key(scope),
            scope.charge(pending.tokens),
            ENQUEUED_TTL_SECONDS,
            scope.limit,
        )
    }

    async fn rollback(&self, pending: &EnqueuedReservation, scopes: &[EnqueuedScope]) {
        if let Err(error) = self.refund_via_redis(pending, scopes).await {
            tracing::warn!(
                "Rollback of partially reserved enqueued tokens failed; leaked increments expire with the TTL: {error}"
            );
        }
    }

    async fn refund_via_redis(
        &self,
        reservation: &EnqueuedReservation,
        scopes: &[EnqueuedScope],
    ) -> Result<(), Failure> {
        for scope in scopes {
            let released = if scope.expires_one_by_one() {
                self.store.enqueued_release(
                    [&reservations_key(scope), &reserved_tokens_key(scope)],
                    &scope.member(reservation.tokens, &reservation.reservation_id),
                )
            } else {
                self.store
                    .enqueued_refund(&counter_key(scope), scope.charge(reservation.tokens))
            };
            match released {
                Some(pending) => pending.await.map_err(Failure::from)?,
                None => {
                    return Err(Failure::raised(
                        "RuntimeError",
                        "no Redis client for the enqueued-token store",
                    ));
                }
            }
        }
        Ok(())
    }

    fn local_counter(&self, scope: &EnqueuedScope) -> i64 {
        match self.store.get_raw_local(&counter_key(scope)) {
            Ok(Some(Local::Number(Number::Int(value)))) => value,
            Ok(Some(Local::Number(Number::Float(value)))) => value.trunc() as i64,
            Ok(_) => 0,
            Err(error) => {
                tracing::warn!(%error, "enqueued-token memory read failed");
                0
            }
        }
    }

    fn set_local_counter(&self, scope: &EnqueuedScope, value: i64) {
        if let Err(error) = self.store.set_raw_local(
            &counter_key(scope),
            Local::Number(Number::Int(value)),
            ttl(),
        ) {
            tracing::warn!(%error, "enqueued-token memory write failed");
        }
    }

    fn live_reservations(&self, scope: &EnqueuedScope, now: f64) -> Vec<(String, f64)> {
        match self.store.get_raw_local(&reservations_key(scope)) {
            Ok(Some(Local::Slots(slots))) => slots
                .into_iter()
                .filter(|(_, expires_at)| *expires_at > now)
                .collect(),
            Ok(_) => Vec::new(),
            Err(error) => {
                tracing::warn!(%error, "enqueued-token memory read failed");
                Vec::new()
            }
        }
    }

    fn local_enqueued(&self, scope: &EnqueuedScope, now: f64) -> i64 {
        if scope.expires_one_by_one() {
            return self
                .live_reservations(scope, now)
                .iter()
                .map(|(member, _)| member_charge(member))
                .sum();
        }
        self.local_counter(scope)
    }

    fn charge_local(
        &self,
        scope: &EnqueuedScope,
        pending: &EnqueuedReservation,
        current: i64,
        now: f64,
    ) {
        if !scope.expires_one_by_one() {
            self.set_local_counter(scope, current + scope.charge(pending.tokens));
            return;
        }
        let entry = (
            scope.member(pending.tokens, &pending.reservation_id),
            now + ENQUEUED_TTL_SECONDS as f64,
        );
        let slots = self
            .live_reservations(scope, now)
            .into_iter()
            .chain(iter::once(entry))
            .collect();
        if let Err(error) =
            self.store
                .refresh_raw_local(&reservations_key(scope), Local::Slots(slots), ttl())
        {
            tracing::warn!(%error, "enqueued-token memory write failed");
        }
    }

    fn release_local(&self, scope: &EnqueuedScope, reservation: &EnqueuedReservation, now: f64) {
        if !scope.expires_one_by_one() {
            let remaining = self.local_counter(scope) - scope.charge(reservation.tokens);
            if remaining > 0 {
                self.set_local_counter(scope, remaining);
            } else if let Err(error) = self.store.delete_raw_local(&counter_key(scope)) {
                tracing::warn!(%error, "enqueued-token memory delete failed");
            }
            return;
        }
        let member = scope.member(reservation.tokens, &reservation.reservation_id);
        let remaining: Vec<(String, f64)> = self
            .live_reservations(scope, now)
            .into_iter()
            .filter(|(held, _)| *held != member)
            .collect();
        let key = reservations_key(scope);
        let written = if remaining.is_empty() {
            self.store.delete_raw_local(&key)
        } else {
            self.store
                .set_raw_local(&key, Local::Slots(remaining), ttl())
        };
        if let Err(error) = written {
            tracing::warn!(%error, "enqueued-token memory write failed");
        }
    }

    fn reserve_in_memory(&self, pending: EnqueuedReservation) -> EnqueuedOutcome {
        let now = self.wall_now();
        {
            let _guard = self.store.enqueued_guard();
            let currents: Vec<i64> = pending
                .scopes
                .iter()
                .map(|scope| self.local_enqueued(scope, now))
                .collect();
            if let Some((scope, current)) = pending
                .scopes
                .iter()
                .zip(&currents)
                .find(|(scope, current)| **current + scope.charge(pending.tokens) > scope.limit)
            {
                return EnqueuedOutcome::OverLimit {
                    scope: scope.clone(),
                    enqueued: *current,
                };
            }
            for (scope, current) in pending.scopes.iter().zip(&currents) {
                self.charge_local(scope, &pending, *current, now);
            }
        }
        EnqueuedOutcome::Reservation(EnqueuedReservation {
            backend: ReservationBackend::Memory,
            owner: self.owner.clone(),
            ..pending
        })
    }

    pub async fn refund(&self, reservation: &EnqueuedReservation) {
        if reservation.tokens <= 0 || reservation.scopes.is_empty() {
            return;
        }
        if reservation.backend == ReservationBackend::Redis {
            if !self.store.has_redis() {
                tracing::warn!(
                    "No Redis client for a Redis-granted enqueued-token refund; leaked increments expire with the TTL"
                );
                return;
            }
            if let Err(error) = self
                .refund_via_redis(reservation, &reservation.scopes)
                .await
            {
                tracing::warn!(
                    "Redis enqueued-token refund failed; leaked increments expire with the TTL: {error}"
                );
            }
            return;
        }
        if reservation.owner != self.owner {
            tracing::warn!(
                "Skipping enqueued-token refund granted in another worker's memory; its counters expire with the TTL"
            );
            return;
        }
        let now = self.wall_now();
        let _guard = self.store.enqueued_guard();
        for scope in &reservation.scopes {
            self.release_local(scope, reservation, now);
        }
    }

    pub async fn save(&self, batch_id: &str, reservation: &EnqueuedReservation) {
        let reserved_at = reservation
            .reserved_at_monotonic
            .unwrap_or_else(|| self.monotonic_now());
        let serialized = serialize_reservation(reservation);
        let elapsed = self.monotonic_now() - reserved_at;
        let ttl_seconds = (ENQUEUED_TTL_SECONDS - elapsed.ceil() as i64).max(1);
        let key = record_key(batch_id);
        if let Some(pending) = self
            .store
            .enqueued_record_save(&key, &serialized, ttl_seconds)
        {
            match pending.await {
                Ok(()) => return,
                Err(error) => redis_failure!(
                    &Failure::from(error),
                    "Redis enqueued-token reservation save failed, falling back to in-memory"
                ),
            }
        }
        if let Err(error) = self.store.set_raw_local(
            &key,
            Local::Text(serialized),
            Duration::from_secs(ttl_seconds.unsigned_abs()),
        ) {
            tracing::warn!(%error, "enqueued-token memory write failed");
        }
    }

    pub async fn pop(&self, batch_id: &str) -> Option<EnqueuedReservation> {
        let key = record_key(batch_id);
        let remote = match self.store.enqueued_record_pop(&key, ENQUEUED_TTL_SECONDS) {
            Some(pending) => pending.await.unwrap_or_else(|error| {
                redis_failure!(
                    &Failure::from(error),
                    "Redis enqueued-token reservation pop failed, falling back to in-memory"
                );
                None
            }),
            None => None,
        };
        let raw = match remote {
            Some(text) if text.is_empty() => {
                self.pop_local(&key);
                return None;
            }
            Some(text) => Some(Local::Text(text)),
            None => self.pop_local(&key),
        }?;
        let parsed = match raw {
            Local::Text(text) => serde_json::from_str::<StoredReservation>(&text).ok(),
            Local::Number(_) | Local::Slots(_) => None,
        };
        match parsed {
            Some(stored) => Some(stored.into_reservation(self.monotonic_now())),
            None => {
                tracing::warn!(
                    batch_id,
                    "Discarding malformed enqueued-token reservation record"
                );
                None
            }
        }
    }

    fn pop_local(&self, key: &str) -> Option<Local> {
        let _guard = self.store.enqueued_guard();
        let stored = self.store.get_raw_local(key).ok().flatten()?;
        if let Err(error) = self.store.delete_raw_local(key) {
            tracing::warn!(%error, "enqueued-token memory delete failed");
        }
        Some(stored)
    }
}

pub fn serialize_reservation(reservation: &EnqueuedReservation) -> String {
    serde_json::to_string(&StoredReservation::of(reservation)).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn tokens() -> EnqueuedTokens {
        WallClock::at(1_000.0).tokens()
    }

    #[derive(Clone)]
    struct WallClock(Arc<Mutex<f64>>);

    impl WallClock {
        fn at(seconds: f64) -> Self {
            Self(Arc::new(Mutex::new(seconds)))
        }

        fn set(&self, seconds: f64) {
            *self.0.lock().unwrap() = seconds;
        }

        fn tokens(&self) -> EnqueuedTokens {
            let clock = Arc::clone(&self.0);
            EnqueuedTokens::new(
                Arc::new(RateLimits::new(None, None)),
                Arc::new(move || *clock.lock().unwrap()),
                Arc::new(|| 100.0),
            )
        }
    }

    fn scope(key: &str, limit: i64) -> EnqueuedScope {
        EnqueuedScope {
            key: key.into(),
            value: "v".into(),
            limit,
            tokens: None,
        }
    }

    fn project_scope(limit: i64, tokens: i64) -> EnqueuedScope {
        EnqueuedScope {
            key: "project_model".into(),
            value: "project-1:gpt-5.5".into(),
            limit,
            tokens: Some(tokens),
        }
    }

    fn model_scope(key: &str, value: &str, limit: i64, tokens: i64) -> EnqueuedScope {
        EnqueuedScope {
            key: key.into(),
            value: value.into(),
            limit,
            tokens: Some(tokens),
        }
    }

    #[rstest]
    #[tokio::test]
    async fn memory_reservations_are_all_or_nothing_and_refund_to_zero() {
        let store = tokens();
        let both = vec![scope("api_key", 100), scope("team", 50)];
        let first = store.reserve(40, both.clone()).await;
        let EnqueuedOutcome::Reservation(granted) = first else {
            panic!("the first reservation fits");
        };
        assert_eq!(
            store.reserve(20, both.clone()).await,
            EnqueuedOutcome::OverLimit {
                scope: scope("team", 50),
                enqueued: 40,
            }
        );
        assert_eq!(store.local_counter(&both[0]), 40);
        store.refund(&granted).await;
        assert_eq!(store.local_counter(&both[0]), 0);
    }

    #[rstest]
    #[tokio::test]
    async fn a_record_pops_once_and_serializes_like_pydantic() {
        let store = tokens();
        let EnqueuedOutcome::Reservation(granted) =
            store.reserve(10, vec![scope("api_key", 100)]).await
        else {
            panic!("fits");
        };
        assert_eq!(granted.reservation_id.len(), 32);
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&serialize_reservation(&granted)).unwrap(),
            json!({"tokens": 10, "scopes": [{"key": "api_key", "value": "v", "limit": 100, "tokens": null}],
                   "backend": "memory", "owner": store.owner, "project_scopes": [], "model_scopes": [],
                   "reservation_id": granted.reservation_id})
        );
        store.save("b", &granted).await;
        assert_eq!(store.pop("b").await, Some(granted));
        assert_eq!(store.pop("b").await, None);
    }

    #[rstest]
    #[tokio::test]
    async fn another_workers_memory_grant_is_not_refunded() {
        let store = tokens();
        let EnqueuedOutcome::Reservation(mut granted) =
            store.reserve(10, vec![scope("api_key", 100)]).await
        else {
            panic!("fits");
        };
        granted.owner = "other".into();
        store.refund(&granted).await;
        assert_eq!(store.local_counter(&scope("api_key", 100)), 10);
    }

    #[rstest]
    #[tokio::test]
    async fn a_project_scope_is_charged_and_refunded_only_its_own_tokens() {
        let store = tokens();
        let scopes = vec![scope("api_key", 1000), project_scope(50, 30)];
        let EnqueuedOutcome::Reservation(granted) = store.reserve(400, scopes.clone()).await else {
            panic!("fits");
        };
        assert_eq!(store.local_counter(&scopes[0]), 400);
        assert_eq!(store.local_counter(&scopes[1]), 30);
        assert_eq!(
            store.reserve(10, vec![project_scope(50, 21)]).await,
            EnqueuedOutcome::OverLimit {
                scope: project_scope(50, 21),
                enqueued: 30,
            }
        );
        store.refund(&granted).await;
        assert_eq!(store.local_counter(&scopes[0]), 0);
        assert_eq!(store.local_counter(&scopes[1]), 0);
    }

    #[rstest]
    #[tokio::test]
    async fn a_saved_record_keeps_project_and_model_scopes_apart_and_restores_them_last() {
        let store = tokens();
        let pool = model_scope("model", "gpt-5.5", 2000, 40);
        let allocation = model_scope("team_model", "team-1:gpt-5.5", 500, 40);
        let EnqueuedOutcome::Reservation(granted) = store
            .reserve(
                40,
                vec![
                    pool.clone(),
                    project_scope(100, 40),
                    allocation.clone(),
                    scope("team", 100),
                ],
            )
            .await
        else {
            panic!("fits");
        };
        let stored: serde_json::Value =
            serde_json::from_str(&serialize_reservation(&granted)).unwrap();
        assert_eq!(
            stored["scopes"],
            json!([{"key": "team", "value": "v", "limit": 100, "tokens": null}])
        );
        assert_eq!(
            stored["project_scopes"],
            json!([{"key": "project_model", "value": "project-1:gpt-5.5", "limit": 100, "tokens": 40}])
        );
        assert_eq!(
            stored["model_scopes"],
            json!([
                {"key": "model", "value": "gpt-5.5", "limit": 2000, "tokens": 40},
                {"key": "team_model", "value": "team-1:gpt-5.5", "limit": 500, "tokens": 40},
            ])
        );
        store.save("b", &granted).await;
        let popped = store.pop("b").await.unwrap();
        assert_eq!(
            popped.scopes,
            vec![scope("team", 100), project_scope(100, 40), pool, allocation]
        );
    }

    #[rstest]
    #[tokio::test]
    async fn a_record_saved_before_model_scopes_still_restores() {
        let store = tokens();
        let record = json!({"tokens": 40, "scopes": [{"key": "team", "value": "v", "limit": 100, "tokens": null}],
                            "backend": "memory", "owner": store.owner,
                            "project_scopes": [{"key": "project_model", "value": "project-1:gpt-5.5",
                                                "limit": 100, "tokens": 40}]});
        store
            .store
            .set_raw_local(&record_key("b"), Local::Text(record.to_string()), ttl())
            .unwrap();
        assert_eq!(
            store.pop("b").await.unwrap().scopes,
            vec![scope("team", 100), project_scope(100, 40)]
        );
    }

    #[rstest]
    #[case::model_pool("model", "gpt-5.5")]
    #[case::team_allocation("team_model", "team-1:gpt-5.5")]
    #[tokio::test]
    async fn each_reservation_expires_on_its_own_however_many_later_reservations_touch_the_scope(
        #[case] key: &str,
        #[case] value: &str,
    ) {
        let clock = WallClock::at(1_000.0);
        let store = clock.tokens();
        let pool = |tokens| model_scope(key, value, 2000, tokens);
        let expires = 1_000.0 + ENQUEUED_TTL_SECONDS as f64;
        let EnqueuedOutcome::Reservation(_) = store.reserve(1224, vec![pool(1224)]).await else {
            panic!("the never-refunded reservation fits");
        };
        clock.set(expires - 1.0);
        let EnqueuedOutcome::Reservation(late) = store.reserve(500, vec![pool(500)]).await else {
            panic!("the later reservation fits");
        };
        store.refund(&late).await;
        assert_eq!(
            store.reserve(1224, vec![pool(1224)]).await,
            EnqueuedOutcome::OverLimit {
                scope: pool(1224),
                enqueued: 1224,
            }
        );
        clock.set(expires + 1.0);
        let EnqueuedOutcome::Reservation(_) = store.reserve(1224, vec![pool(1224)]).await else {
            panic!("the first reservation expired TTL seconds after it was made");
        };
    }

    #[rstest]
    #[tokio::test]
    async fn a_popped_record_keeps_its_reservation_id_so_its_refund_releases_the_pool() {
        let store = tokens();
        let pool = |tokens| model_scope("model", "gpt-5.5", 2000, tokens);
        let EnqueuedOutcome::Reservation(granted) = store.reserve(1224, vec![pool(1224)]).await
        else {
            panic!("fits");
        };
        store.save("b", &granted).await;
        let popped = store.pop("b").await.unwrap();
        assert_eq!(popped.reservation_id, granted.reservation_id);
        store.refund(&popped).await;
        let EnqueuedOutcome::Reservation(_) = store.reserve(2000, vec![pool(2000)]).await else {
            panic!("the refunded reservation no longer holds pool tokens");
        };
    }

    #[rstest]
    fn a_legacy_record_defaults_to_redis() {
        let parsed: EnqueuedReservation =
            serde_json::from_value(json!({"tokens": 5, "scopes": []})).unwrap();
        assert_eq!(parsed.backend, ReservationBackend::Redis);
    }
}
