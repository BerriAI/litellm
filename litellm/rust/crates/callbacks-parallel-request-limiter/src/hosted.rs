use litellm_callbacks::{Abort, CallbackError, EstimatedOutputTokens, Host, HostCall};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

use crate::{
    engine::{Ctx, RpmCharge, Unverifiable},
    estimate::{self, EstimateRequest, Out},
    limiter::{Estimate, ParallelRequestLimiter, PreCallFacts},
    refusal,
    state::LimiterState,
};

const GENAI_CALL_TYPES: [&str; 4] = estimate::GENAI_CALL_TYPES;
const RESPONSES_CALL_TYPES: [&str; 2] = ["aresponses", "responses"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tokens(pub i64);

impl<'de> Deserialize<'de> for Tokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        crate::python::saturating_int(deserializer).map(Self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideTokens(pub i64, pub f64);

impl<'de> Deserialize<'de> for WideTokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let saturated = crate::python::saturating_int(&value).map_err(serde::de::Error::custom)?;
        let exact = crate::python::int_as_float(&value)
            .ok_or_else(|| serde::de::Error::custom(format!("an int was expected, not {value}")))?;
        Ok(Self(saturated, exact))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionalTokens(pub Option<i64>);

impl<'de> Deserialize<'de> for OptionalTokens {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        crate::python::saturating_optional_int(deserializer).map(Self)
    }
}

#[derive(Serialize)]
pub struct ConfiguredOutputTokens {}

impl HostCall for ConfiguredOutputTokens {
    const NAME: &'static str = "configured_output_tokens";
    type Reply = OptionalTokens;
}

#[derive(Serialize)]
pub struct WriteOutputCap {
    pub cap: i64,
}

impl HostCall for WriteOutputCap {
    const NAME: &'static str = "write_output_cap";
    type Reply = bool;
}

/// The input and output estimate of a request only Python's estimator reads: one carrying image,
/// audio, video or file media, whose tokens Python prices per model, or a value that is not JSON,
/// and whether it counted embedding media no deployment prices as text.
#[derive(Serialize)]
pub struct MediaEstimate {
    pub min_configured_tpm_limit: Option<i64>,
    pub configured_output_tokens: Option<i64>,
    pub include_media: bool,
}

impl HostCall for MediaEstimate {
    const NAME: &'static str = "media_estimate";
    type Reply = (WideTokens, WideTokens, bool);
}

#[derive(Serialize)]
pub struct PreciseInputTokens {}

impl HostCall for PreciseInputTokens {
    const NAME: &'static str = "precise_input_tokens";
    type Reply = Tokens;
}

#[derive(Serialize)]
struct RecordMcpRpm {
    charges: Vec<RpmCharge>,
}

impl HostCall for RecordMcpRpm {
    const NAME: &'static str = "record_mcp_rpm";
    type Reply = ();
}

pub struct Reservation<'a> {
    pub host: &'a Host,
    pub body: Option<Value>,
    pub call_type: &'a str,
    pub model: Option<&'a str>,
    pub configured: Option<&'a EstimatedOutputTokens>,
}

fn saturate_to_i64(count: i128) -> i64 {
    i64::try_from(count).unwrap_or(if count < 0 { i64::MIN } else { i64::MAX })
}

fn typed_configured(configured: &EstimatedOutputTokens, model: Option<&str>) -> Option<i64> {
    let per_model = |found: Option<i64>| found.filter(|_| model.is_some());
    per_model(configured.key_per_model)
        .or(configured.key_default)
        .or(per_model(configured.team_per_model))
        .or(configured.team_default)
}

/// Writes `cap` into `body` where the route of `call_type` reads its output cap.
pub fn write_output_cap(body: &mut Value, call_type: &str, cap: i64) {
    let Value::Object(request) = body else {
        return;
    };
    if GENAI_CALL_TYPES.contains(&call_type) {
        let field = estimate::genai_config_field(request)
            .unwrap_or_default()
            .unwrap_or("config");
        let mut config = match request.get(field) {
            Some(Value::Object(config)) => config.clone(),
            _ => Map::new(),
        };
        config.insert("maxOutputTokens".to_owned(), Value::from(cap));
        request.insert(field.to_owned(), Value::Object(config));
        return;
    }
    let field = if RESPONSES_CALL_TYPES.contains(&call_type) {
        "max_output_tokens"
    } else {
        "max_tokens"
    };
    request.insert(field.to_owned(), Value::from(cap));
}

enum Stop {
    Refused(Box<Abort>),
    Raised(CallbackError),
}

impl From<Unverifiable> for Stop {
    fn from(Unverifiable: Unverifiable) -> Self {
        Self::Refused(Box::new(refusal::unverifiable()))
    }
}

impl From<litellm_callbacks::HostCallError> for Stop {
    fn from(error: litellm_callbacks::HostCallError) -> Self {
        Self::Raised(error.into())
    }
}

fn stop_on_abort(abort: Option<Abort>) -> Result<(), Stop> {
    abort.map_or(Ok(()), |abort| Err(Stop::Refused(Box::new(abort))))
}

impl Reservation<'_> {
    fn request(
        &self,
        min_configured_tpm_limit: Option<i64>,
        configured: Option<i64>,
        include_media: bool,
    ) -> Option<EstimateRequest<'_>> {
        Some(EstimateRequest {
            data: self.body.as_ref()?,
            call_type: self.call_type,
            min_configured_tpm_limit,
            configured_output_tokens: configured.map(i128::from),
            include_media,
        })
    }

    async fn configured_output_tokens(&self) -> Result<Option<i64>, Stop> {
        match self.configured {
            Some(configured) if configured.rejected.as_ref().is_none_or(Vec::is_empty) => {
                Ok(typed_configured(configured, self.model))
            }
            Some(_) => Ok(self.host.call(ConfiguredOutputTokens {}).await?.0),
            None => Ok(None),
        }
    }

    async fn write_cap(&mut self, cap: Option<i64>) -> Result<bool, Stop> {
        let Some(cap) = cap else {
            return Ok(false);
        };
        let applied = self.host.call(WriteOutputCap { cap }).await?;
        if applied && let Some(body) = self.body.as_mut() {
            write_output_cap(body, self.call_type, cap);
        }
        Ok(applied)
    }

    /// The Rust estimate, or Python's for a request with media or a value only Python reads, as
    /// saturated counts and the exact values the PTU settlement compares in floating point.
    async fn estimate(
        &self,
        response: Option<Out<(i128, i128)>>,
        call: MediaEstimate,
    ) -> Result<TokenEstimate, Stop> {
        match response {
            Some(Ok((input, output))) => Ok(TokenEstimate {
                input: saturate_to_i64(input),
                output: saturate_to_i64(output),
                exact: (input as f64, output as f64),
                counts_unpriced_media: false,
            }),
            _ => {
                let (
                    WideTokens(input, wide_input),
                    WideTokens(output, wide_output),
                    unpriced_media,
                ) = self.host.call(call).await?;
                Ok(TokenEstimate {
                    input,
                    output,
                    exact: (wide_input, wide_output),
                    counts_unpriced_media: unpriced_media,
                })
            }
        }
    }
}

/// A request's token estimate as saturated counts, the exact values the PTU settlement compares
/// in floating point, and whether it counted media it has no price for.
struct TokenEstimate {
    input: i64,
    output: i64,
    exact: (f64, f64),
    counts_unpriced_media: bool,
}

impl ParallelRequestLimiter {
    pub(crate) async fn pre_call_hosted(
        &self,
        state: &LimiterState,
        held: &LimiterState,
        facts: PreCallFacts,
        ctx: Ctx<'_>,
        reservation: Reservation<'_>,
        record_mcp_rpm: bool,
    ) -> Result<Option<Abort>, CallbackError> {
        let host = reservation.host;
        let mut charges = record_mcp_rpm.then(Vec::new);
        match self
            .admit_hosted(state, held, facts, ctx, reservation, charges.as_mut())
            .await
        {
            Ok(()) => {
                if let Some(charges) = charges.filter(|charges| !charges.is_empty()) {
                    host.call(RecordMcpRpm { charges }).await?;
                }
                Ok(None)
            }
            Err(Stop::Refused(abort)) => Ok(Some(*abort)),
            Err(Stop::Raised(error)) => Err(error),
        }
    }

    async fn admit_hosted(
        &self,
        state: &LimiterState,
        held: &LimiterState,
        facts: PreCallFacts,
        ctx: Ctx<'_>,
        reservation: Reservation<'_>,
        charges: Option<&mut Vec<RpmCharge>>,
    ) -> Result<(), Stop> {
        stop_on_abort(self.first_pass(state, &facts, ctx, charges).await?)?;
        if !state.stash().first_pass_admitted {
            return Ok(());
        }
        if !facts.nested_tool_call {
            return self.reserve_hosted(state, facts, ctx, reservation).await;
        }
        held.stash().owned = true;
        let reserved = self
            .reserve_hosted(held, facts.clone(), ctx, reservation)
            .await;
        self.give_back_tool_call_reservation(
            state,
            &facts,
            held,
            matches!(reserved, Err(Stop::Refused(_))),
            ctx,
        )
        .await;
        reserved
    }

    async fn reserve_hosted(
        &self,
        state: &LimiterState,
        facts: PreCallFacts,
        ctx: Ctx<'_>,
        mut reservation: Reservation<'_>,
    ) -> Result<(), Stop> {
        let plan = self.plan(state);
        let cap = self.cap_settings();
        let configured = if plan.reserves {
            reservation.configured_output_tokens().await?
        } else {
            None
        };
        let cap_applied = plan.reserves
            && reservation
                .write_cap(self.implicit_output_cap(state, plan.min_tpm_limit, configured, false))
                .await?;
        let facts = match plan.min_tpm_limit.filter(|_| plan.reserves) {
            Some(min) => {
                let split = reservation
                    .request(Some(min), configured, true)
                    .map(|request| estimate::input_and_output_tokens(request, &cap));
                let TokenEstimate {
                    input,
                    output,
                    exact,
                    counts_unpriced_media,
                } = reservation
                    .estimate(
                        split,
                        MediaEstimate {
                            min_configured_tpm_limit: Some(min),
                            configured_output_tokens: configured,
                            include_media: true,
                        },
                    )
                    .await?;
                let estimated_tokens = saturate_to_i64(i128::from(input) + i128::from(output));
                if let Some(declared) = configured
                    && estimated_tokens > min
                {
                    tracing::debug!(
                        "Reserving {estimated_tokens} tokens for model {} (declared default_estimated_output_tokens={declared} plus the input estimate) exceeds the smallest TPM limit this request is charged against ({min}), so it cannot be admitted even against an empty window. Lower the declared estimate or raise the TPM limit.",
                        facts.requested_model.as_deref().unwrap_or("None"),
                    );
                }
                let (ptu_estimate, ptu_exact) = if plan.ptu {
                    (
                        Some(Estimate {
                            input_tokens: input,
                            output_tokens: output,
                            explicit_output_cap: false,
                        }),
                        Some(exact),
                    )
                } else {
                    (None, None)
                };
                PreCallFacts {
                    estimated_tokens: Some(estimated_tokens),
                    ptu_estimate,
                    ptu_exact,
                    counts_unpriced_media,
                    ..facts
                }
            }
            None => facts,
        };
        if plan.reserves {
            stop_on_abort(self.reserve_tokens(state, &facts, ctx).await?)?;
        }
        if !plan.has_io {
            return Ok(());
        }
        let split = reservation
            .request(plan.min_otpm_limit, None, false)
            .map(|request| estimate::input_and_output_tokens(request, &cap));
        let TokenEstimate {
            output: output_tokens,
            ..
        } = reservation
            .estimate(
                split,
                MediaEstimate {
                    min_configured_tpm_limit: plan.min_otpm_limit,
                    configured_output_tokens: None,
                    include_media: false,
                },
            )
            .await?;
        let Tokens(input_tokens) = reservation.host.call(PreciseInputTokens {}).await?;
        reservation
            .write_cap(self.implicit_output_cap(state, plan.min_otpm_limit, None, cap_applied))
            .await?;
        let explicit_output_cap = state.stash().cap.explicit || cap_applied;
        let facts = PreCallFacts {
            io_estimate: Some(Estimate {
                input_tokens,
                output_tokens,
                explicit_output_cap,
            }),
            ..facts
        };
        let amount = self.reservation_amount(&facts);
        stop_on_abort(self.reserve_io(state, &facts, amount, ctx).await?)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::chat("acompletion", json!({"max_tokens": 900}), json!({"max_tokens": 25}))]
    #[case::responses("aresponses", json!({}), json!({"max_output_tokens": 25}))]
    #[case::genai_config("agenerate_content", json!({"config": {"a": 1}}), json!({"config": {"a": 1, "maxOutputTokens": 25}}))]
    #[case::genai_generation_config(
        "agenerate_content",
        json!({"generationConfig": {"a": 1}}),
        json!({"generationConfig": {"a": 1, "maxOutputTokens": 25}})
    )]
    #[case::genai_neither("generate_content", json!({}), json!({"config": {"maxOutputTokens": 25}}))]
    #[case::genai_snake_case(
        "agenerate_content",
        json!({"generation_config": {"a": 1}}),
        json!({"generation_config": {"a": 1, "maxOutputTokens": 25}})
    )]
    #[case::genai_empty_config_yields(
        "generate_content",
        json!({"config": {}, "generationConfig": {"a": 1}}),
        json!({"config": {}, "generationConfig": {"a": 1, "maxOutputTokens": 25}})
    )]
    fn an_applied_cap_lands_where_python_writes_it(
        #[case] call_type: &str,
        #[case] body: Value,
        #[case] expected: Value,
    ) {
        let mut body = body;
        write_output_cap(&mut body, call_type, 25);
        assert_eq!(body, expected);
    }

    #[rstest]
    #[case::key_model(Some("m"), Some(7))]
    #[case::no_model(None, Some(3))]
    fn the_configured_estimate_prefers_the_key_then_the_team(
        #[case] model: Option<&str>,
        #[case] expected: Option<i64>,
    ) {
        let configured = EstimatedOutputTokens {
            key_per_model: Some(7),
            key_default: None,
            team_per_model: Some(9),
            team_default: Some(3),
            ..EstimatedOutputTokens::default()
        };
        assert_eq!(typed_configured(&configured, model), expected);
    }
}
