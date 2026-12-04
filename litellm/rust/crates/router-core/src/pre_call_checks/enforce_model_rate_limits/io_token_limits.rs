//! The `itpm`/`otpm` half of `enforce_model_rate_limits`: an attempt reserves its estimated input
//! against the deployment's input tokens per minute and its output cap against its output tokens
//! per minute, then settles the reservation on the tokens it used.

use std::time::{Duration, SystemTime};

use litellm_router_types::Spelled;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::whole;
use crate::{
    cache::{LimitCounter, LimitKind, RouterCache},
    error::{AttemptError, Error, FailureKind, RaisedBy, Refused},
    health::current_minute,
    host::{IoTokenFacts, TokenUsage},
    registry::Deployment,
};

/// `RoutingArgsTTL`: a window's counter outlives its minute by nothing.
const MINUTE: Duration = Duration::from_secs(60);
/// The output a request reserves when neither it nor the model catalog caps its output.
const UNCAPPED_OUTPUT: u64 = 4096;
/// The largest increment the usage store takes (`MAX_INCREMENT`).
const MAX_INCREMENT: u64 = i64::MAX as u64;
/// The output caps a chat request and a Responses request name.
const CHAT_OUTPUT_CAPS: &[&str] = &["max_tokens", "max_completion_tokens"];
const RESPONSES_OUTPUT_CAPS: &[&str] = &["max_output_tokens"];

/// What an attempt took from each of its deployment's token windows.
#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct IoReservation {
    pub input: Option<Taken>,
    pub output: Option<Taken>,
}

/// Tokens taken from one window's counter.
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
pub struct Taken {
    pub counter: LimitCounter,
    pub tokens: u64,
}

/// `get_deployment_io_token_limits`: on the entry itself, then `litellm_params`, then `model_info`.
struct IoLimits {
    itpm: Option<u64>,
    otpm: Option<u64>,
}

fn whole_tokens(value: &Value) -> Option<u64> {
    Spelled::<f64>::deserialize(value)
        .ok()
        .and_then(|spelled| spelled.lax())
        .map(|tokens| tokens.max(0.0) as u64)
}

fn written(section: &Map<String, Value>, key: &str) -> Option<u64> {
    section
        .get(key)
        .filter(|value| !value.is_null())
        .and_then(whole_tokens)
}

impl IoLimits {
    fn of(deployment: &Deployment) -> Self {
        let declared = |key: &str, param: &Option<Spelled<f64>>| {
            written(&deployment.extra, key)
                .or_else(|| {
                    param
                        .as_ref()
                        .and_then(Spelled::lax)
                        .map(|tokens| tokens.max(0.0) as u64)
                })
                .or_else(|| written(&deployment.model_info.raw, key))
        };
        Self {
            itpm: declared("itpm", &deployment.params.itpm),
            otpm: declared("otpm", &deployment.params.otpm),
        }
    }
}

/// An input the host could not count reserves one token rather than the whole window, which would
/// hold every other request back until this one settles.
fn input_reservation(estimated: u64) -> u64 {
    estimated.max(1)
}

/// The request's own cap, else the deployment's, no higher than the model's largest output or the
/// window's share an uncapped request may take.
fn output_reservation(deployment: &Deployment, facts: &IoTokenFacts, otpm: u64) -> u64 {
    if let Some(requested) = facts.requested_output {
        return requested;
    }
    let model_max = written(&deployment.model_info.raw, "max_output_tokens")
        .or(facts.catalog_max_output)
        .unwrap_or(UNCAPPED_OUTPUT);
    let share = ((otpm as f64 * facts.output_share) as u64).max(1);
    let default = model_max.min(share);
    let caps = match facts.responses {
        true => RESPONSES_OUTPUT_CAPS,
        false => CHAT_OUTPUT_CAPS,
    };
    let deployment_cap = caps
        .iter()
        .find_map(|key| written(&deployment.raw_params, key));
    deployment_cap.map_or(default, |cap| cap.min(default))
}

fn counter(deployment: &Deployment, kind: LimitKind, now: SystemTime) -> LimitCounter {
    LimitCounter {
        deployment_id: deployment.id.clone(),
        model: deployment.params.model.clone(),
        kind,
        window: current_minute(now),
    }
}

fn refused(deployment: &Deployment, kind: LimitKind, limit: u64, usage: f64) -> Error {
    refused_with_room(deployment, kind, limit, usage, false)
}

fn refused_with_room(
    deployment: &Deployment,
    kind: LimitKind,
    limit: u64,
    usage: f64,
    has_room: bool,
) -> Error {
    let name: &'static str = kind.into();
    Error::Attempt {
        failure: AttemptError {
            num_retries: deployment.num_retries(),
            detail: Some(
                format!(
                    "Model rate limit exceeded. {} limit={limit}, current usage={}",
                    name.to_uppercase(),
                    whole(usage),
                )
                .into(),
            ),
            ..AttemptError::new(FailureKind::RateLimit, Some(429))
        },
        raised_by: RaisedBy::PreCallCheck(Box::new(Refused {
            deployment_id: deployment.id.clone(),
            resets_in: MINUTE,
            has_room,
        })),
    }
}

/// Why a window could not be reserved from.
enum NotTaken {
    Refused(Error),
    /// The store failed: the attempt goes ahead with nothing reserved.
    Unrecorded,
}

/// Take `tokens` from the window, handing them back when that passes its limit.
async fn take(
    cache: &impl RouterCache,
    deployment: &Deployment,
    counter: &LimitCounter,
    tokens: u64,
    limit: u64,
) -> Result<(), NotTaken> {
    if tokens == 0 {
        return Ok(());
    }
    if tokens > limit.min(MAX_INCREMENT) {
        return Err(NotTaken::Refused(refused(
            deployment,
            counter.kind,
            limit,
            tokens as f64,
        )));
    }
    let amount = signed(tokens);
    let count = cache
        .add_limit_usage(counter, amount, MINUTE)
        .await
        .map_err(|_| NotTaken::Unrecorded)?;
    match count {
        Some(count) if count > limit as f64 => {
            give_back(cache, counter, amount).await;
            Err(NotTaken::Refused(refused(
                deployment,
                counter.kind,
                limit,
                count,
            )))
        }
        _ => Ok(()),
    }
}

async fn give_back(cache: &impl RouterCache, counter: &LimitCounter, amount: i64) {
    if let Err(error) = cache.add_limit_usage(counter, -amount, MINUTE).await {
        tracing::debug!(%error, "the io token reservation was not handed back");
    }
}

/// Reserve the attempt's input, then its output, handing the input back when the output is refused.
/// A store that fails reserves nothing.
pub(crate) async fn reserve(
    cache: &impl RouterCache,
    deployment: &Deployment,
    facts: &IoTokenFacts,
    now: SystemTime,
) -> Result<Option<IoReservation>, Error> {
    let limits = IoLimits::of(deployment);
    if (limits.itpm.is_none() && limits.otpm.is_none()) || deployment.params.model.is_empty() {
        return Ok(None);
    }
    let input = limits.itpm.map(|limit| {
        (
            Taken {
                counter: counter(deployment, LimitKind::Itpm, now),
                tokens: input_reservation(facts.input_tokens),
            },
            limit,
        )
    });
    let output = limits.otpm.map(|limit| {
        (
            Taken {
                counter: counter(deployment, LimitKind::Otpm, now),
                tokens: output_reservation(deployment, facts, limit),
            },
            limit,
        )
    });
    if let Some((taken, limit)) = &input {
        match take(cache, deployment, &taken.counter, taken.tokens, *limit).await {
            Ok(()) => {}
            Err(NotTaken::Refused(error)) => return Err(error),
            Err(NotTaken::Unrecorded) => return Ok(None),
        }
    }
    if let Some((taken, limit)) = &output {
        let outcome = take(cache, deployment, &taken.counter, taken.tokens, *limit).await;
        if outcome.is_err()
            && let Some((held, _)) = &input
        {
            give_back(cache, &held.counter, signed(held.tokens)).await;
        }
        match outcome {
            Ok(()) => {}
            Err(NotTaken::Refused(error)) => return Err(error),
            Err(NotTaken::Unrecorded) => return Ok(None),
        }
    }
    Ok(Some(IoReservation {
        input: input.map(|(taken, _)| taken),
        output: output.map(|(taken, _)| taken),
    }))
}

/// The tokens an answer used, as the io token windows count them.
#[derive(Debug, PartialEq)]
struct IoUsed {
    input: u64,
    output: u64,
}

impl IoUsed {
    /// Input is the prompt less what it read from a prompt cache, and output is every completion
    /// token, reasoning included.
    fn of(split: &TokenUsage) -> Self {
        let (cache_read, output) = (split.cache_read, split.output);
        Self {
            input: split
                .prompt_tokens
                .saturating_sub(cache_read.text + cache_read.audio + cache_read.image),
            output: output.text + output.audio + output.image + output.video + split.reasoning,
        }
    }
}

fn signed(tokens: u64) -> i64 {
    i64::try_from(tokens).unwrap_or(i64::MAX)
}

/// What one Responses websocket turn of `input_tokens` would bring `deployment`'s input window to,
/// when that passes its limit: `Some((count before the turn, limit))`.
async fn passes_input_window(
    cache: &impl RouterCache,
    deployment: &Deployment,
    input_tokens: u64,
    now: SystemTime,
) -> Option<(f64, u64)> {
    let limit = IoLimits::of(deployment).itpm?;
    let counter = counter(deployment, LimitKind::Itpm, now);
    let count = cache
        .shared_limit_usage(&counter)
        .await
        .ok()
        .flatten()
        .unwrap_or(0.0);
    (count + input_reservation(input_tokens) as f64 > limit as f64).then_some((count, limit))
}

/// A Responses websocket turn reserves nothing, since it is charged what it used when it finishes,
/// but it is refused when its input would pass the input window or the output window is already
/// full. Refused on the input of a window that still had room, the deployment does not cool down: a
/// smaller turn fits.
pub(crate) async fn admit_turn(
    cache: &impl RouterCache,
    deployment: &Deployment,
    input_tokens: u64,
    now: SystemTime,
) -> Result<Option<IoReservation>, Error> {
    let limits = IoLimits::of(deployment);
    if (limits.itpm.is_none() && limits.otpm.is_none()) || deployment.params.model.is_empty() {
        return Ok(None);
    }
    if let Some((count, limit)) = passes_input_window(cache, deployment, input_tokens, now).await {
        let with_turn = count + input_reservation(input_tokens) as f64;
        return Err(refused_with_room(
            deployment,
            LimitKind::Itpm,
            limit,
            with_turn,
            count < limit as f64,
        ));
    }
    if let Some(limit) = limits.otpm {
        let counter = counter(deployment, LimitKind::Otpm, now);
        if let Ok(Some(count)) = cache.shared_limit_usage(&counter).await
            && count >= limit as f64
        {
            return Err(refused(deployment, LimitKind::Otpm, limit, count));
        }
    }
    let nothing = |kind, limit: Option<u64>| {
        limit.map(|_| Taken {
            counter: counter(deployment, kind, now),
            tokens: 0,
        })
    };
    Ok(Some(IoReservation {
        input: nothing(LimitKind::Itpm, limits.itpm),
        output: nothing(LimitKind::Otpm, limits.otpm),
    }))
}

/// A new socket's first turn of `input_tokens` would pass `deployment`'s input window, which still
/// has room for a smaller one.
pub(crate) async fn misses_turn_room(
    cache: &impl RouterCache,
    deployment: &Deployment,
    input_tokens: u64,
    now: SystemTime,
) -> bool {
    passes_input_window(cache, deployment, input_tokens, now)
        .await
        .is_some_and(|(count, limit)| count < limit as f64)
}

/// `io_token_reconcile_success`: each window is charged what the answer used instead of what its
/// attempt reserved. A refund goes back to the minute that held the reservation, and usage above
/// it to the minute the attempt finished in. A usage with no `split` keeps the reservation, since
/// tokens the windows cannot tell apart are no reason to refund it.
pub(crate) async fn settle(
    cache: &impl RouterCache,
    reservation: &IoReservation,
    split: Option<&TokenUsage>,
    now: SystemTime,
) {
    let Some(split) = split else {
        tracing::debug!("io token usage missing; keeping the reservation");
        return;
    };
    let used = IoUsed::of(split);
    let increments: Vec<(LimitCounter, i64, Duration)> = [
        (reservation.input.as_ref(), used.input),
        (reservation.output.as_ref(), used.output),
    ]
    .into_iter()
    .filter_map(|(taken, used)| {
        let taken = taken?;
        let delta = signed(used) - signed(taken.tokens);
        let counter = match delta > 0 {
            true => LimitCounter {
                window: current_minute(now),
                ..taken.counter.clone()
            },
            false => taken.counter.clone(),
        };
        (delta != 0).then_some((counter, delta, MINUTE))
    })
    .collect();
    add(cache, &increments).await;
}

/// Every token the attempt reserved goes back to the minute that held it.
pub(crate) async fn hand_back(cache: &impl RouterCache, reservation: &IoReservation) {
    let increments: Vec<(LimitCounter, i64, Duration)> = [&reservation.input, &reservation.output]
        .into_iter()
        .flatten()
        .filter(|taken| taken.tokens != 0)
        .map(|taken| (taken.counter.clone(), -signed(taken.tokens), MINUTE))
        .collect();
    add(cache, &increments).await;
}

async fn add(cache: &impl RouterCache, increments: &[(LimitCounter, i64, Duration)]) {
    if increments.is_empty() {
        return;
    }
    if let Err(error) = cache.add_limit_usages(increments).await {
        tracing::debug!(%error, "the io token reservation was not settled");
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn deployment(params: Value, model_info: Value) -> Deployment {
        let spec = serde_json::from_value(json!({
            "model_name": "m",
            "litellm_params": params,
            "model_info": model_info,
        }))
        .unwrap();
        Deployment::from_spec(spec).unwrap()
    }

    fn facts(
        requested_output: Option<u64>,
        responses: bool,
        catalog_max_output: Option<u64>,
    ) -> IoTokenFacts {
        IoTokenFacts {
            input_tokens: 10,
            requested_output,
            responses,
            catalog_max_output,
            output_share: 0.25,
            opens_socket: false,
        }
    }

    #[rstest]
    #[case::the_request_cap_wins(json!({"max_tokens": 5}), json!({}), facts(Some(700), false, Some(64)), 700)]
    #[case::the_catalog_max_under_the_share(json!({}), json!({}), facts(None, false, Some(64)), 64)]
    #[case::the_share_under_the_catalog_max(json!({}), json!({}), facts(None, false, Some(100_000)), 250)]
    #[case::the_unmapped_default_under_the_share(json!({}), json!({}), facts(None, false, None), 250)]
    #[case::model_info_max_over_the_catalog(json!({}), json!({"max_output_tokens": 30}), facts(None, false, Some(64)), 30)]
    #[case::a_chat_deployment_cap(json!({"max_tokens": 20}), json!({}), facts(None, false, Some(64)), 20)]
    #[case::a_responses_request_reads_only_its_cap(json!({"max_tokens": 20}), json!({}), facts(None, true, Some(64)), 64)]
    #[case::a_responses_deployment_cap(json!({"max_output_tokens": "12"}), json!({}), facts(None, true, Some(64)), 12)]
    fn an_attempt_reserves_the_output_python_reserves(
        #[case] extra_params: Value,
        #[case] model_info: Value,
        #[case] facts: IoTokenFacts,
        #[case] reserved: u64,
    ) {
        let params = json!({"model": "a/b", "otpm": 1000})
            .as_object()
            .into_iter()
            .chain(extra_params.as_object())
            .flatten()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<Map<_, _>>();
        let deployment = deployment(Value::Object(params), model_info);
        assert_eq!(output_reservation(&deployment, &facts, 1000), reserved);
    }

    /// An in-memory store whose output window refuses every write, as a Redis error would.
    #[derive(Default)]
    struct OutputUnwritable(crate::cache::InMemoryRouterCache);

    impl RouterCache for OutputUnwritable {
        async fn get_cooldowns(
            &self,
            ids: &[String],
        ) -> Result<Vec<Option<crate::health::CooldownValue>>, litellm_cache::Error> {
            self.0.get_cooldowns(ids).await
        }
        async fn put_cooldown(
            &self,
            id: &str,
            cooldown: &crate::health::CooldownValue,
            ttl: Duration,
        ) -> Result<(), litellm_cache::Error> {
            self.0.put_cooldown(id, cooldown, ttl).await
        }
        async fn increment_allowed_fails(
            &self,
            id: &str,
            suffix: Option<&str>,
            ttl: Duration,
        ) -> Result<f64, litellm_cache::Error> {
            self.0.increment_allowed_fails(id, suffix, ttl).await
        }
        async fn add_usage(
            &self,
            window: &crate::cache::UsageWindow,
            tokens: f64,
            requests: f64,
        ) -> Result<(), litellm_cache::Error> {
            self.0.add_usage(window, tokens, requests).await
        }
        async fn add_request(
            &self,
            window: &crate::cache::UsageWindow,
        ) -> Result<(), litellm_cache::Error> {
            self.0.add_request(window).await
        }
        async fn get_usage(
            &self,
            window: &crate::cache::UsageWindow,
        ) -> Result<crate::cache::UsageCounts, litellm_cache::Error> {
            self.0.get_usage(window).await
        }
        async fn health_states(
            &self,
        ) -> Result<
            std::collections::HashMap<String, crate::cache::HealthState>,
            litellm_cache::Error,
        > {
            self.0.health_states().await
        }
        async fn get_outcomes(
            &self,
            id: &str,
        ) -> Result<crate::cache::Outcomes, litellm_cache::Error> {
            self.0.get_outcomes(id).await
        }
        async fn count_success(&self, id: &str) -> Result<(), litellm_cache::Error> {
            self.0.count_success(id).await
        }
        async fn count_failure(&self, id: &str) -> Result<(), litellm_cache::Error> {
            self.0.count_failure(id).await
        }
        async fn limit_usage(
            &self,
            counter: &LimitCounter,
            limit: f64,
        ) -> Result<Option<f64>, litellm_cache::Error> {
            self.0.limit_usage(counter, limit).await
        }
        async fn shared_limit_usage(
            &self,
            counter: &LimitCounter,
        ) -> Result<Option<f64>, litellm_cache::Error> {
            self.0.shared_limit_usage(counter).await
        }
        async fn add_limit_usage(
            &self,
            counter: &LimitCounter,
            amount: i64,
            ttl: Duration,
        ) -> Result<Option<f64>, litellm_cache::Error> {
            match counter.kind {
                LimitKind::Otpm => Err(litellm_cache::Error::Unavailable(None)),
                _ => self.0.add_limit_usage(counter, amount, ttl).await,
            }
        }
        async fn add_limit_usages(
            &self,
            increments: &[(LimitCounter, i64, Duration)],
        ) -> Result<Option<Vec<f64>>, litellm_cache::Error> {
            self.0.add_limit_usages(increments).await
        }
    }

    fn limited(limits: Value) -> Deployment {
        let params = json!({"model": "a/b"})
            .as_object()
            .into_iter()
            .chain(limits.as_object())
            .flatten()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<Map<_, _>>();
        deployment(Value::Object(params), json!({"id": "d1"}))
    }

    async fn held(cache: &impl RouterCache, kind: LimitKind) -> Option<f64> {
        let counter = LimitCounter {
            deployment_id: "d1".to_owned(),
            model: "a/b".to_owned(),
            kind,
            window: current_minute(std::time::UNIX_EPOCH),
        };
        cache.limit_usage(&counter, f64::MAX).await.unwrap()
    }

    /// An input the host could not count still takes one token, so a request it misjudged cannot
    /// slip past a full window, and a request asking for no output takes none.
    #[tokio::test]
    async fn an_uncounted_input_takes_one_token_and_no_requested_output_takes_none() {
        let cache = crate::cache::InMemoryRouterCache::default();
        let facts = IoTokenFacts {
            input_tokens: 0,
            ..facts(Some(0), false, None)
        };

        let reservation = reserve(
            &cache,
            &limited(json!({"itpm": 10, "otpm": 10})),
            &facts,
            std::time::UNIX_EPOCH,
        )
        .await
        .unwrap()
        .unwrap();

        assert_eq!(
            (
                reservation.input.map(|taken| taken.tokens),
                reservation.output.map(|taken| taken.tokens),
                held(&cache, LimitKind::Itpm).await,
                held(&cache, LimitKind::Otpm).await,
            ),
            (Some(1), Some(0), Some(1.0), None)
        );
    }

    /// A store that fails the output hands the input back, and the attempt goes ahead reserving
    /// nothing.
    #[tokio::test]
    async fn a_store_failing_the_output_hands_the_input_back_and_reserves_nothing() {
        let cache = OutputUnwritable::default();

        let reservation = reserve(
            &cache,
            &limited(json!({"itpm": 100, "otpm": 100})),
            &facts(Some(20), false, None),
            std::time::UNIX_EPOCH,
        )
        .await
        .unwrap();

        assert_eq!(
            (reservation, held(&cache, LimitKind::Itpm).await),
            (None, Some(0.0))
        );
    }

    fn split(prompt_tokens: u64, cache_read: u64, output: [u64; 2], reasoning: u64) -> TokenUsage {
        TokenUsage {
            prompt_tokens,
            cache_read: crate::host::CacheReads {
                text: cache_read,
                ..Default::default()
            },
            output: crate::host::Modalities {
                text: output[0],
                audio: output[1],
                ..Default::default()
            },
            reasoning,
        }
    }

    #[rstest]
    #[case::cache_reads_and_reasoning(split(1200, 1024, [44, 0], 256), IoUsed { input: 176, output: 300 })]
    #[case::audio_output(split(50, 0, [20, 100], 0), IoUsed { input: 50, output: 120 })]
    #[case::cache_reads_beside_cache_writes(split(2572, 2048, [40, 0], 0), IoUsed { input: 524, output: 40 })]
    #[case::cache_reads_above_the_prompt(split(10, 30, [5, 0], 0), IoUsed { input: 0, output: 5 })]
    fn an_answer_uses_its_uncached_input_and_all_its_output(
        #[case] split: TokenUsage,
        #[case] used: IoUsed,
    ) {
        assert_eq!(IoUsed::of(&split), used);
    }

    #[rstest]
    #[case::on_the_entry(json!({"model_name": "m", "itpm": 1, "litellm_params": {"model": "a/b", "itpm": 2}}), (Some(1), None))]
    #[case::in_litellm_params(json!({"model_name": "m", "litellm_params": {"model": "a/b", "otpm": "3"}, "model_info": {"otpm": 4}}), (None, Some(3)))]
    #[case::in_model_info(json!({"model_name": "m", "litellm_params": {"model": "a/b"}, "model_info": {"itpm": 5}}), (Some(5), None))]
    fn a_deployment_declares_its_io_limits_where_python_looks(
        #[case] entry: Value,
        #[case] expected: (Option<u64>, Option<u64>),
    ) {
        let limits =
            IoLimits::of(&Deployment::from_spec(serde_json::from_value(entry).unwrap()).unwrap());
        assert_eq!((limits.itpm, limits.otpm), expected);
    }
}
