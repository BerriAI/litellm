//! The limiter's entry points outside the V2 pre-call: the body-free check, provider capacity, MCP
//! servers, Responses WebSocket turns, router fallback targets, proxy sub-calls, batches and the
//! Skills Hub. Each builds its descriptors with the pre-call's builder from the same typed key
//! records, then reads, charges or reserves them on the shared engine.

use std::collections::BTreeSet;

use litellm_callbacks::{Abort, CallbackError, KeyIdentity, KeyLimits, LimiterRequest};
use litellm_redis_store::RequestRedis;
use serde::Deserialize;
use serde_json::Value;

use crate::{
    builder::{AuthMetadata, BuildError, Lookups, Request, Selection},
    descriptor::Descriptor,
    engine::{Ctx, Unverifiable},
    limiter::{
        ParallelRequestLimiter, PolicyFacts, agent_policy, auth_members, customer_scopes,
        min_tpm_limit, python_int_error, request_facts,
    },
    logged::{UsageObject, settled_tokens},
    refusal,
    settings::TokenRateLimitType,
    socket_turn::{ReservedTurn, TurnTokens, reserved_turn, turn_amounts},
    state::LimiterState,
    status::Response,
};

/// What an entry point does with the descriptors it built.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Action {
    /// Only build them.
    #[default]
    Build,
    /// `should_rate_limit`: read, or check and increment by one request.
    Check {
        #[serde(default)]
        read_only: bool,
        #[serde(default)]
        skip_tpm_check: bool,
        #[serde(default)]
        parallel_slot_id: Option<String>,
        #[serde(default)]
        skip_parallel_check: bool,
    },
    /// All-or-nothing check and increment of every descriptor by the same amounts.
    Charge {
        #[serde(default)]
        requests: i64,
        #[serde(default)]
        tokens: i64,
    },
    /// Reserve the input estimate on ITPM and the output estimate on OTPM.
    ReserveIo {
        input_tokens: i64,
        output_tokens: i64,
    },
    SettleIo {
        input_tokens: i64,
        output_tokens: i64,
    },
    /// Charge the tokens a request used, counted as a logged success counts them, to every token
    /// window, opening one where none is open.
    SettleUsage {
        #[serde(default)]
        usage: Option<UsageObject>,
        #[serde(default)]
        rate_limit_type: Value,
        #[serde(default)]
        embedding: bool,
    },
    /// Reserve a router fallback target's per-model limits, recording the model on the request.
    FallbackTarget { model: String },
    /// Reserve one Responses WebSocket turn on every token window, the PTU share weighted.
    ReserveSocketTurn(TurnTokens),
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct ScopedInputs {
    pub key_identity: Option<KeyIdentity>,
    pub key_limits: Option<KeyLimits>,
    pub limiter_request: Option<LimiterRequest>,
    pub requested_model: Option<String>,
    pub metadata: AuthMetadata,
    pub lookups: Lookups,
    pub selection: Selection,
    pub action: Action,
    pub policy: PolicyFacts,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Built { min_tpm_limit: Option<i64> },
    Checked(Result<Response, Unverifiable>),
    Allowed(bool),
    ReservedTurn(Result<ReservedTurn, Unverifiable>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Scoped {
    pub descriptors: Vec<Descriptor>,
    pub outcome: Outcome,
}

fn decode_error(what: &str, error: impl std::fmt::Display) -> CallbackError {
    CallbackError::Failed(format!("the scoped limiter {what} do not decode: {error}"))
}

/// The descriptors an entry point checks and the team model scopes that count cached tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selected {
    pub descriptors: Vec<Descriptor>,
    pub cached_counting_scopes: BTreeSet<(String, String)>,
}

impl ParallelRequestLimiter {
    /// The descriptors an entry point checks, or the Python error the Python builder raised.
    pub fn scoped_descriptors(
        &self,
        inputs: &ScopedInputs,
    ) -> Result<Result<Selected, Abort>, CallbackError> {
        let limits = inputs.key_limits.clone();
        let (rpm_limit_type, tpm_limit_type, model_has_failures) = match inputs.selection {
            Selection::Batch { .. } => (None, None, false),
            Selection::SubCall => (
                limits
                    .as_ref()
                    .and_then(|limits| limits.rpm_limit_type.clone()),
                limits
                    .as_ref()
                    .and_then(|limits| limits.tpm_limit_type.clone()),
                false,
            ),
            _ => (
                limits
                    .as_ref()
                    .and_then(|limits| limits.rpm_limit_type.clone()),
                limits
                    .as_ref()
                    .and_then(|limits| limits.tpm_limit_type.clone()),
                inputs.lookups.model_has_failures,
            ),
        };
        let lookups = Lookups {
            managed_agent_policy: agent_policy(
                limits
                    .as_ref()
                    .and_then(|limits| limits.managed_agent_policy.as_ref()),
            )?,
            invoked_agent_policy: agent_policy(
                limits
                    .as_ref()
                    .and_then(|limits| limits.invoked_agent_policy.as_ref()),
            )?,
            model_has_failures,
            ..inputs.lookups.clone()
        };
        let metadata = AuthMetadata {
            customer_scopes: customer_scopes(limits.as_ref()),
            ..inputs.metadata.clone()
        };
        let request = request_facts(inputs.limiter_request.clone())?;
        let auth = auth_members(inputs.key_identity.clone(), limits)?;
        let requested_model = inputs
            .requested_model
            .as_deref()
            .filter(|model| !model.is_empty());
        let builder = Request {
            auth: &auth,
            rpm_limit_type: rpm_limit_type.as_deref(),
            tpm_limit_type: tpm_limit_type.as_deref(),
            metadata: &metadata,
            lookups: &lookups,
            request: &request,
            requested_model,
            window_size: self.engine().settings().window_size,
        };
        let built = match builder.select(&inputs.selection) {
            Ok(built) => built,
            Err(BuildError::Python { exception, message }) => {
                return Ok(Err(refusal::python_error(&exception, &message)));
            }
            Err(error) => return Err(CallbackError::Failed(error.to_string())),
        };
        match serde_json::from_value(Value::Array(built)) {
            Ok(descriptors) => Ok(Ok(Selected {
                descriptors,
                cached_counting_scopes: builder.cached_counting_scopes(),
            })),
            Err(error) => {
                let message = error.to_string();
                match python_int_error(&message) {
                    Some((exception, raised)) => Ok(Err(refusal::python_error(exception, raised))),
                    None => Err(decode_error("descriptors", message)),
                }
            }
        }
    }

    /// Build an entry point's descriptors and run its action on the shared engine. An empty set
    /// is never sent to the engine: it admits.
    pub async fn run_scoped(
        &self,
        inputs: ScopedInputs,
        state: Option<&LimiterState>,
        request: Option<&RequestRedis>,
    ) -> Result<Result<Scoped, Abort>, CallbackError> {
        let Selected {
            descriptors,
            cached_counting_scopes,
        } = match self.scoped_descriptors(&inputs)? {
            Ok(selected) => selected,
            Err(abort) => return Ok(Err(abort)),
        };
        let ctx = Ctx {
            policy: inputs.policy.into(),
            request,
        };
        let empty = descriptors.is_empty();
        let ceiling = inputs.lookups.ptu_ceiling.as_ref();
        let outcome = match inputs.action {
            Action::Build => Outcome::Built {
                min_tpm_limit: min_tpm_limit(&descriptors, ceiling),
            },
            Action::ReserveSocketTurn(turn) => {
                let amounts =
                    match turn_amounts(&descriptors, ceiling, turn, &cached_counting_scopes) {
                        Ok(amounts) => amounts,
                        Err(abort) => return Ok(Err(*abort)),
                    };
                let increments: Vec<(i64, i64)> =
                    amounts.iter().map(|amount| (0, *amount)).collect();
                let response = self
                    .engine()
                    .atomic_check_and_increment(&descriptors, &increments, ctx)
                    .await;
                Outcome::ReservedTurn(reserved_turn(
                    response,
                    &descriptors,
                    &amounts,
                    self.engine().settings().window_size,
                ))
            }
            Action::FallbackTarget { model } => {
                match self
                    .fallback_target_allowed(
                        state,
                        descriptors.clone(),
                        &model,
                        inputs.policy,
                        request,
                    )
                    .await
                {
                    Ok(allowed) => Outcome::Allowed(allowed),
                    Err(abort) => return Ok(Err(*abort)),
                }
            }
            _ if empty => Outcome::Checked(Ok(Response::ok(Vec::new()))),
            Action::Check {
                read_only,
                skip_tpm_check,
                parallel_slot_id,
                skip_parallel_check,
            } => Outcome::Checked(
                self.engine()
                    .should_rate_limit(
                        &descriptors,
                        read_only,
                        skip_tpm_check,
                        parallel_slot_id.as_deref(),
                        skip_parallel_check,
                        ctx,
                    )
                    .await,
            ),
            Action::Charge { requests, tokens } => {
                let increments = vec![(requests, tokens); descriptors.len()];
                Outcome::Checked(
                    self.engine()
                        .atomic_check_and_increment(&descriptors, &increments, ctx)
                        .await,
                )
            }
            Action::ReserveIo {
                input_tokens,
                output_tokens,
            } => Outcome::Checked(
                self.engine()
                    .reserve_io_tokens(&descriptors, input_tokens, output_tokens, ctx)
                    .await
                    .map(|reserved| reserved.response),
            ),
            Action::SettleIo {
                input_tokens,
                output_tokens,
            } => {
                self.engine()
                    .settle_io_tokens(&descriptors, input_tokens, output_tokens, ctx)
                    .await;
                Outcome::Checked(Ok(Response::ok(Vec::new())))
            }
            Action::SettleUsage {
                usage,
                rate_limit_type,
                embedding,
            } => {
                let tokens = settled_tokens(
                    usage.as_ref(),
                    TokenRateLimitType::from_setting(&rate_limit_type),
                    embedding,
                );
                let increments: Vec<_> = descriptors
                    .iter()
                    .filter(|descriptor| {
                        tokens > 0 && descriptor.limits().tokens_per_unit.is_some()
                    })
                    .map(|descriptor| self.engine().tokens_increment(&descriptor.scope(), tokens))
                    .collect();
                self.engine()
                    .increment_with_ttl_preservation(&increments, ctx)
                    .await;
                Outcome::Checked(Ok(Response::ok(Vec::new())))
            }
        };
        Ok(Ok(Scoped {
            descriptors,
            outcome,
        }))
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::builder::{
        TpdLimit, batch_descriptors, skill_hub_publish_descriptor, socket_turn_tpm_windows,
        sub_call_descriptor,
    };

    fn descriptor(key: &str, value: &str, requests: Value, tokens: Value) -> Value {
        json!({"key": key, "value": value, "rate_limit": {
            "requests_per_unit": requests, "tokens_per_unit": tokens, "max_parallel_requests": null,
            "window_size": 60}})
    }

    #[rstest]
    fn a_socket_turn_keeps_only_token_windows_and_adds_unbuilt_agent_windows() {
        let built = vec![
            descriptor("api_key", "k", json!(5), json!(100)),
            descriptor("user", "u", json!(5), json!(null)),
            descriptor("model_per_project_itpm", "p:m", json!(null), json!(9)),
            descriptor("agent", "a", json!(null), json!(7)),
        ];
        let agent_windows = vec![
            descriptor("agent", "a", json!(null), json!(70)),
            descriptor("agent_session", "a:s", json!(null), json!(8)),
        ];
        assert_eq!(
            socket_turn_tpm_windows(built, &agent_windows, false),
            vec![
                json!({"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 100, "window_size": 60}}),
                json!({"key": "agent", "value": "a", "rate_limit": {"tokens_per_unit": 7, "window_size": 60}}),
                json!({"key": "agent_session", "value": "a:s", "rate_limit": {"tokens_per_unit": 8, "window_size": 60}}),
            ]
        );
    }

    #[rstest]
    #[case::responses_turn_checks_the_ptu_share(false, vec![
        json!({"key": "model_per_team_ptu", "value": "t:m",
            "rate_limit": {"tokens_per_unit": 6, "window_size": 60}}),
    ])]
    #[case::realtime_turn_checks_input_and_output_windows(true, vec![
        json!({"key": "model_per_project_itpm", "value": "p:m",
            "rate_limit": {"tokens_per_unit": 9, "window_size": 60}}),
        json!({"key": "model_per_project_otpm", "value": "p:m",
            "rate_limit": {"tokens_per_unit": 4, "window_size": 60}}),
        json!({"key": "model_per_key_itpm", "value": "k:m",
            "rate_limit": {"tokens_per_unit": 8, "window_size": 60}}),
        json!({"key": "model_per_team_otpm", "value": "t:m",
            "rate_limit": {"tokens_per_unit": 3, "window_size": 60}}),
    ])]
    fn a_socket_turn_checks_the_ptu_share_or_input_and_output_windows_by_which_its_turns_charge(
        #[case] project_io: bool,
        #[case] checked: Vec<Value>,
    ) {
        let built = vec![
            descriptor("model_per_project_itpm", "p:m", json!(null), json!(9)),
            descriptor("model_per_project_otpm", "p:m", json!(null), json!(4)),
            descriptor("model_per_key_itpm", "k:m", json!(null), json!(8)),
            descriptor("model_per_team_otpm", "t:m", json!(null), json!(3)),
            descriptor("model_per_team_ptu", "t:m", json!(null), json!(6)),
        ];
        assert_eq!(socket_turn_tpm_windows(built, &[], project_io), checked);
    }

    #[rstest]
    #[case::caller_wide_rpm_is_dropped("team", json!(null))]
    #[case::model_rpm_is_kept("model_per_team", json!(3))]
    fn a_sub_call_keeps_token_limits_and_only_model_rpm(
        #[case] key: &str,
        #[case] requests: Value,
    ) {
        assert_eq!(
            sub_call_descriptor(&descriptor(key, "t", json!(3), json!(40))),
            json!({"key": key, "value": "t", "rate_limit": {
                "requests_per_unit": requests, "tokens_per_unit": 40, "window_size": 60}})
        );
    }

    #[rstest]
    fn a_daily_token_limit_replaces_the_scopes_minute_descriptor() {
        let descriptors = batch_descriptors(
            vec![
                descriptor("api_key", "k", json!(5), json!(100)),
                descriptor("team", "t", json!(5), json!(100)),
            ],
            &[
                TpdLimit {
                    key: "api_key".to_owned(),
                    value: json!("k"),
                    limit: json!(1000),
                },
                TpdLimit {
                    key: "end_user".to_owned(),
                    value: json!(null),
                    limit: json!(10),
                },
            ],
        );
        assert_eq!(
            descriptors,
            vec![
                descriptor("team", "t", json!(5), json!(100)),
                json!({"key": "api_key_tpd", "value": "k", "rate_limit": {
                    "requests_per_unit": null, "tokens_per_unit": 1000, "window_size": 86_400}}),
            ]
        );
    }

    #[rstest]
    fn an_mcp_call_charges_the_key_every_granting_team_and_the_server() {
        let Value::Object(auth) = json!({"api_key": "k", "team_id": "t"}) else {
            unreachable!("the auth facts are an object")
        };
        let built = Request {
            auth: &auth,
            rpm_limit_type: None,
            tpm_limit_type: None,
            metadata: &AuthMetadata::default(),
            lookups: &Lookups::default(),
            request: &crate::builder::RequestFacts::default(),
            requested_model: None,
            window_size: 60,
        }
        .select(&Selection::Mcp(Box::new(crate::builder::McpScope {
            server_name: Some("s".to_owned()),
            server_id: json!("sid"),
            server_rpm: json!(9),
            key_rpm_limit: json!({"s": 3}),
            team_rpm_limit: json!(null),
            source_team_rpm_limits: vec![
                ("t".to_owned(), json!({"s": 4})),
                ("u".to_owned(), json!({"s": 5})),
            ],
        })))
        .unwrap();
        let rpm = |key: &str, value: &str, limit: i64| {
            json!({"key": key, "value": value, "rate_limit": {
                "requests_per_unit": limit, "tokens_per_unit": null, "window_size": 60}})
        };
        assert_eq!(
            built,
            vec![
                rpm("mcp_per_key", "k:s", 3),
                rpm("mcp_per_team", "t:s", 4),
                rpm("mcp_per_team", "u:s", 5),
                rpm("mcp_server", "sid", 9),
            ]
        );
    }

    #[rstest]
    fn tag_objects_select_only_the_limits_set_on_the_requests_tags() {
        let Value::Object(auth) =
            json!({"api_key": "k", "team_id": "t", "rpm_limit": 5, "tpm_limit": 50})
        else {
            unreachable!("the auth facts are an object")
        };
        let metadata = AuthMetadata {
            key_tag_rpm_limit: json!({"a": 3}),
            ..AuthMetadata::default()
        };
        let lookups = Lookups {
            candidates: vec!["m".to_owned()],
            tag_limits: vec![
                (json!("a"), json!(2), json!(null)),
                (json!("b"), json!(null), json!(20)),
                (json!("unsent"), json!(1), json!(1)),
            ],
            ..Lookups::default()
        };
        let built = Request {
            auth: &auth,
            rpm_limit_type: None,
            tpm_limit_type: None,
            metadata: &metadata,
            lookups: &lookups,
            request: &crate::builder::RequestFacts {
                tags: vec![json!("a"), json!("b"), json!("no-limit"), json!("a")],
                ..crate::builder::RequestFacts::default()
            },
            requested_model: Some("m"),
            window_size: 60,
        }
        .select(&Selection::TagObjects)
        .unwrap();
        let tag = |value: &str, requests: Value, tokens: Value| {
            json!({"key": "tag", "value": value, "rate_limit": {
                "requests_per_unit": requests, "tokens_per_unit": tokens, "window_size": 60}})
        };
        assert_eq!(
            built,
            vec![
                tag("a", json!(2), json!(null)),
                tag("b", json!(null), json!(20))
            ]
        );
        let tokens = Request {
            auth: &auth,
            rpm_limit_type: None,
            tpm_limit_type: None,
            metadata: &metadata,
            lookups: &lookups,
            request: &crate::builder::RequestFacts {
                tags: vec![json!("a"), json!("b"), json!("no-limit"), json!("a")],
                ..crate::builder::RequestFacts::default()
            },
            requested_model: Some("m"),
            window_size: 60,
        }
        .select(&Selection::TagObjectTokens)
        .unwrap();
        assert_eq!(
            tokens,
            vec![
                json!({"key": "tag", "value": "b", "rate_limit": {"tokens_per_unit": 20, "window_size": 60}})
            ]
        );
    }

    #[rstest]
    fn the_skill_hub_budget_is_ten_a_minute() {
        assert_eq!(
            skill_hub_publish_descriptor("h"),
            json!({"key": "skill_hub_publish", "value": "h", "rate_limit": {
                "requests_per_unit": 10, "window_size": 60}})
        );
    }
}
