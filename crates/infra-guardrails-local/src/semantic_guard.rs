//! `semantic_guard` (§8.20.10): the last user turn of a request, or the response, is embedded by
//! a model of the gateway and compared with the example utterances of named routes. A route
//! matches when the cosine similarity of the text to its closest utterance reaches the route's
//! threshold, and the best matching route decides. The embedding goes through the request's
//! `ModelCaller`, so it is admitted, routed and billed under the caller's scopes and hard
//! budgets, and is never guardrailed itself.
//!
//! The utterances travel in the same embedding call as the text, so the vectors always come from
//! the model the instance names and are never shared between groups. A reply that does not hold
//! one usable vector per input (a missing vector, a zero vector, vectors of different lengths) is
//! a failure, never a pass. The reference implementation's `passthrough` action is not offered:
//! an instance either blocks or flags. The two built-in routes are the reference templates.

use futures_util::future::BoxFuture;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Score, Verdict,
};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, Metering, ModeSet, ModelCallError,
    ResolvedGuardrail,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use crate::llm_judge::{failure_of, subject};

const DEFAULT_THRESHOLD: f64 = 0.75;
const DEFAULT_MAX_INPUT_CHARS: usize = 8_000;
const ROUTES_MAX: usize = 20;
const UTTERANCES_MAX: usize = 500;
const UTTERANCE_CHARS_MAX: usize = 1_000;
const NAME_CHARS_MAX: usize = 64;

const PROMPT_INJECTION: &str = include_str!("../data/semantic_routes/prompt_injection.yaml");
const SQL_INJECTION: &str = include_str!("../data/semantic_routes/sql_injection.yaml");

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum OnFlagged {
    #[default]
    Block,
    Flag,
}

#[derive(Debug, Deserialize)]
struct RouteFile {
    route_name: String,
    similarity_threshold: Option<f64>,
    utterances: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomRoute {
    route_name: String,
    #[serde(rename = "description")]
    _description: Option<String>,
    similarity_threshold: Option<f64>,
    utterances: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    embedding_model: String,
    similarity_threshold: Option<f64>,
    #[serde(default)]
    route_templates: Vec<String>,
    #[serde(default)]
    custom_routes: Vec<CustomRoute>,
    #[serde(default)]
    on_flagged_action: OnFlagged,
}

struct Route {
    name: String,
    threshold: f64,
    utterances: Vec<String>,
}

struct Settings {
    group: String,
    routes: Vec<Route>,
    on_flagged: OnFlagged,
}

fn threshold_of(value: Option<f64>, fallback: f64, path: &str) -> Result<f64, ConfigError> {
    let threshold = value.unwrap_or(fallback);
    if threshold > 0.0 && threshold <= 1.0 {
        Ok(threshold)
    } else {
        Err(invalid(path))
    }
}

fn route_of(
    (name, utterances): (String, Vec<String>),
    threshold: f64,
    path: &str,
) -> Result<Route, ConfigError> {
    let name_ok = !name.is_empty()
        && name.chars().count() <= NAME_CHARS_MAX
        && DetectionLabel::new(&name).is_ok();
    let utterances_ok = !utterances.is_empty()
        && utterances
            .iter()
            .all(|u| !u.trim().is_empty() && u.chars().count() <= UTTERANCE_CHARS_MAX);
    if !name_ok || !utterances_ok {
        return Err(invalid(path));
    }
    Ok(Route {
        name,
        threshold,
        utterances,
    })
}

fn builtin(name: &str) -> Option<&'static str> {
    match name {
        "prompt_injection" => Some(PROMPT_INJECTION),
        "sql_injection" => Some(SQL_INJECTION),
        _ => None,
    }
}

fn template_route(name: &str, fallback: f64) -> Result<Route, ConfigError> {
    let source = builtin(name).ok_or_else(|| invalid("route_templates"))?;
    let file: RouteFile = serde_yaml::from_str(source).map_err(|_| invalid("route_templates"))?;
    let threshold = threshold_of(file.similarity_threshold, fallback, "route_templates")?;
    route_of(
        (file.route_name, file.utterances),
        threshold,
        "route_templates",
    )
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if wire.embedding_model.is_empty() || wire.embedding_model.len() > 256 {
        return Err(invalid("embedding_model"));
    }
    let fallback = threshold_of(
        wire.similarity_threshold,
        DEFAULT_THRESHOLD,
        "similarity_threshold",
    )?;
    let templates = wire
        .route_templates
        .iter()
        .map(|name| template_route(name, fallback));
    let customs = wire.custom_routes.into_iter().map(|route| {
        let threshold = threshold_of(route.similarity_threshold, fallback, "custom_routes")?;
        route_of(
            (route.route_name, route.utterances),
            threshold,
            "custom_routes",
        )
    });
    let routes = templates.chain(customs).collect::<Result<Vec<_>, _>>()?;
    let mut names = routes
        .iter()
        .map(|route| route.name.as_str())
        .collect::<Vec<_>>();
    names.sort_unstable();
    names.dedup();
    let total: usize = routes.iter().map(|route| route.utterances.len()).sum();
    if routes.is_empty() {
        return Err(invalid("route_templates"));
    }
    if routes.len() > ROUTES_MAX || names.len() != routes.len() || total > UTTERANCES_MAX {
        return Err(invalid("custom_routes"));
    }
    Ok(Settings {
        group: wire.embedding_model,
        routes,
        on_flagged: wire.on_flagged_action,
    })
}

fn cosine(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let (mut dot, mut norm_a, mut norm_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denominator = (norm_a * norm_b).sqrt();
    (denominator.is_finite() && denominator > 0.0 && dot.is_finite()).then(|| dot / denominator)
}

/// The best matching route and its similarity: for each route the closest utterance, a route
/// matching when that reaches its threshold, the highest of the matching routes winning.
fn best_match<'r>(
    routes: &'r [Route],
    query: &[f32],
    mut vectors: &[Vec<f32>],
) -> Result<Option<(&'r Route, f64)>, DriverFailure> {
    let mut best: Option<(&Route, f64)> = None;
    for route in routes {
        let (own, rest) = vectors.split_at(route.utterances.len());
        vectors = rest;
        let mut closest = f64::MIN;
        for vector in own {
            let similarity = cosine(query, vector).ok_or(DriverFailure::Error)?;
            closest = closest.max(similarity);
        }
        if closest >= route.threshold && best.is_none_or(|(_, held)| closest > held) {
            best = Some((route, closest));
        }
    }
    Ok(best)
}

#[derive(Debug, Default)]
pub struct SemanticGuardDriver;

impl SemanticGuardDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for SemanticGuardDriver {
    fn name(&self) -> &'static str {
        "semantic_guard"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(DEFAULT_MAX_INPUT_CHARS)
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Metered(Metering {
            provider: "gateway".to_owned(),
            model: "model_call".to_owned(),
            units: Vec::new(),
            in_spend: true,
            free_on_failure: false,
            unit_prices: Default::default(),
        })
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let text = subject(cx.input);
            if text.is_empty() {
                return Ok(Verdict::Allow);
            }
            let expected = 1 + s.routes.iter().map(|r| r.utterances.len()).sum::<usize>();
            let inputs = std::iter::once(text)
                .chain(s.routes.iter().flat_map(|r| r.utterances.iter().cloned()))
                .collect::<Vec<_>>();
            let reply = cx
                .models
                .embed(&s.group, inputs)
                .await
                .map_err(failure_of)?;
            let Some((query, vectors)) = reply
                .vectors
                .split_first()
                .filter(|_| reply.vectors.len() == expected)
            else {
                return Err(failure_of(ModelCallError::Unavailable));
            };
            let Some((route, similarity)) = best_match(&s.routes, query, vectors)? else {
                return Ok(Verdict::Allow);
            };
            let report = Detection {
                categories: DetectionLabel::new(&route.name).into_iter().collect(),
                score: Score::new(similarity as f32),
                entities: Vec::new(),
            };
            Ok(match s.on_flagged {
                OnFlagged::Flag => Verdict::Flag(report),
                OnFlagged::Block => Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: "the text matches a blocked semantic route".to_owned(),
                    categories: report.categories.clone(),
                    detection: Some(report),
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                }),
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
