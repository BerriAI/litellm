//! `presidio` (§8.20.10): Microsoft Presidio analyzer `POST {api_base}/analyze`. Every text is
//! analyzed for the entities the instance configures (`pii_entities_config`: entity type to
//! `BLOCK` or `MASK`). A finding at or above the entity's score threshold (the instance's
//! `score_threshold`, default 0.5) of a `BLOCK` entity blocks the request. Findings of `MASK`
//! entities are replaced in the text by `<ENTITY_TYPE>`, which is the default `replace` operator
//! of Presidio's anonymizer, computed here from the analyzer's offsets so that no second host
//! is needed (the anonymizer runs on its own port, the egress is pinned to one origin).
//! Overlapping findings are merged into one span that keeps the entity of the higher score.
//!
//! Failing closed: the answer must be a list of findings with integer offsets inside the text, a
//! score and an entity type, anything else is a failure. When the instance has a `BLOCK`
//! entity an analyzer failure is `ForcedClosed`: no `on_error` setting can turn a failed PII
//! check into an allow of something that was meant to be blocked.
//!
//! The call and the answer are from the vendor's OpenAPI document
//! (https://github.com/microsoft/presidio, `docs/api-docs/api-docs.yml`, read 2026-11-21). The
//! analyzer has no authentication, so none is sent.
//!
//! `output_parse_pii` makes the masking reversible: a `pre_call` finding becomes the token
//! `<ENTITY_N>` and the request's [`PiiVault`] keeps the original, a `post_call` check restores
//! the tokens in the response without calling the analyzer (the response is not analyzed in that
//! mode), and a stream restores them through the vault stage of its guard. The instance must be
//! mounted for both `pre_call` and `post_call`. Tool call arguments are not restored. Not
//! implemented: ad hoc recognizers, the anonymizer's other operators. Unverified: the
//! error body of the analyzer, the body size limit (the text is cut at `max_chunk_chars`
//! characters and each piece is its own call, so a PII entity that straddles a cut can be
//! missed), whether `score_threshold` is inclusive, the behaviour for a language the analyzer
//! has not loaded, and billing (self hosted, none).

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use http::header::HeaderName;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::{GuardrailEdits, TextEdit, Verdict};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::native::{
    Piece, blocked, checked_base, json_answer, max_calls, pieces, rewritten, send_json,
    within_bound,
};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, PiiVault,
    ResolvedGuardrail, Unmetered, VaultError,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

const CATEGORY: &str = "presidio";
const DEFAULT_LANGUAGE: &str = "en";
const DEFAULT_THRESHOLD: f64 = 0.5;
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=400_000;
const ENTITIES_MAX: usize = 200;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "UPPERCASE")]
enum Action {
    Block,
    Mask,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: String,
    pii_entities_config: BTreeMap<String, Action>,
    language: Option<String>,
    score_threshold: Option<f64>,
    #[serde(default)]
    score_thresholds: BTreeMap<String, f64>,
    #[serde(default)]
    allow_insecure_http: bool,
    #[serde(default)]
    output_parse_pii: bool,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    entities: BTreeMap<String, Action>,
    language: String,
    default_threshold: f64,
    thresholds: BTreeMap<String, f64>,
    max_chunk_chars: usize,
    reversible: bool,
    max_calls: usize,
}

fn unit(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

fn entity_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if wire.pii_entities_config.is_empty()
        || wire.pii_entities_config.len() > ENTITIES_MAX
        || !wire.pii_entities_config.keys().all(|name| entity_ok(name))
    {
        return Err(invalid("pii_entities_config"));
    }
    let language = wire.language.unwrap_or_else(|| DEFAULT_LANGUAGE.to_owned());
    if language.len() != 2 || !language.bytes().all(|b| b.is_ascii_lowercase()) {
        return Err(invalid("language"));
    }
    let default_threshold = wire.score_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !unit(default_threshold) {
        return Err(invalid("score_threshold"));
    }
    if let Some((name, _)) = wire
        .score_thresholds
        .iter()
        .find(|(name, level)| !wire.pii_entities_config.contains_key(*name) || !unit(**level))
    {
        return Err(invalid(&format!("score_thresholds.{name}")));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        base: checked_base(&wire.api_base, wire.allow_insecure_http)?,
        entities: wire.pii_entities_config,
        language,
        default_threshold,
        thresholds: wire.score_thresholds,
        max_chunk_chars,
        reversible: wire.output_parse_pii,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

#[derive(Debug, Clone, PartialEq)]
struct Finding {
    start: usize,
    end: usize,
    score: f64,
    entity: String,
}

/// The findings of one analyzer answer for a text of `len` characters, or `None` when the
/// answer is not a well formed list.
fn findings(answer: &Value, len: usize) -> Option<Vec<Finding>> {
    answer
        .as_array()?
        .iter()
        .map(|item| {
            let start = usize::try_from(item.get("start")?.as_u64()?).ok()?;
            let end = usize::try_from(item.get("end")?.as_u64()?).ok()?;
            let score = item.get("score")?.as_f64()?;
            let entity = item.get("entity_type")?.as_str()?.to_owned();
            (start < end && end <= len && unit(score)).then_some(Finding {
                start,
                end,
                score,
                entity,
            })
        })
        .collect()
}

/// Merges overlapping findings into spans, each named after its highest scoring entity.
fn merged(mut found: Vec<Finding>) -> Vec<Finding> {
    found.sort_by_key(|f| (f.start, std::cmp::Reverse(f.end)));
    let mut out: Vec<Finding> = Vec::new();
    for next in found {
        match out.last_mut() {
            Some(last) if next.start < last.end => {
                last.end = last.end.max(next.end);
                if next.score > last.score {
                    last.score = next.score;
                    last.entity = next.entity;
                }
            }
            _ => out.push(next),
        }
    }
    out
}

fn masked(text: &str, spans: &[Finding], vault: Option<&PiiVault>) -> Result<String, VaultError> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for span in spans {
        out.extend(chars.get(at..span.start).unwrap_or_default());
        match vault {
            Some(vault) => {
                let original: String = chars
                    .get(span.start..span.end)
                    .unwrap_or_default()
                    .iter()
                    .collect();
                out.push_str(&vault.token_for(&span.entity, &original)?);
            }
            None => out.push_str(&format!("<{}>", span.entity)),
        }
        at = span.end;
    }
    out.extend(chars.get(at..).unwrap_or_default());
    Ok(out)
}

fn restored(texts: &[&TextRef], vault: &PiiVault) -> Verdict {
    let edits: Vec<TextEdit> = texts
        .iter()
        .filter_map(|text| {
            let replacement = vault.restore(&text.text);
            (replacement != text.text).then(|| TextEdit {
                path: text.path.clone(),
                span: None,
                replacement,
            })
        })
        .collect();
    if edits.is_empty() {
        return Verdict::Allow;
    }
    Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    })
}

#[derive(Debug, Default)]
pub struct PresidioDriver;

impl PresidioDriver {
    pub fn new() -> Self {
        Self
    }

    async fn analyze(
        &self,
        cx: &GuardrailCx<'_>,
        s: &Settings,
        piece: &Piece,
    ) -> Result<Vec<Finding>, DriverFailure> {
        let body = json!({
            "text": piece.body,
            "language": s.language,
            "entities": s.entities.keys().collect::<Vec<_>>(),
        });
        let url = endpoint(&s.base, "/analyze")?;
        let no_headers: Vec<(HeaderName, http::HeaderValue)> = Vec::new();
        let response = send_json(cx.egress, &url, no_headers, &body).await?;
        let len = piece.body.chars().count();
        findings(&json_answer(&response)?, len).ok_or(DriverFailure::Error)
    }

    fn threshold(s: &Settings, entity: &str) -> f64 {
        s.thresholds
            .get(entity)
            .copied()
            .unwrap_or(s.default_threshold)
    }
}

impl GuardrailDriver for PresidioDriver {
    fn name(&self) -> &'static str {
        "presidio"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall, Mode::DuringCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            mask: true,
            modify: true,
            flag: true,
            reversible_mask: true,
            ..Capabilities::default()
        }
    }

    fn restores(&self, cfg: &ResolvedGuardrail) -> bool {
        settings(cfg).is_ok_and(|s| s.reversible)
    }

    /// The vendor's charge is the operator's, under its own contract or deployment (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::OperatorBorne)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let tokenize = s.reversible && cx.mode == Mode::PreCall;
            if s.reversible && cx.mode == Mode::PostCall {
                let texts: Vec<&TextRef> = cx.input.texts.iter().collect();
                return Ok(restored(&texts, cx.vault));
            }
            let forced = s.entities.values().any(|a| *a == Action::Block);
            let failed = |failure: DriverFailure| {
                if forced {
                    DriverFailure::ForcedClosed
                } else {
                    failure
                }
            };
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let pieces = pieces(&texts, s.max_chunk_chars);
            within_bound(pieces.len(), s.max_calls).map_err(failed)?;
            let mut replaced: Vec<Option<String>> = vec![None; pieces.len()];
            for (slot, piece) in replaced.iter_mut().zip(&pieces) {
                let kept: Vec<Finding> = self
                    .analyze(cx, &s, piece)
                    .await
                    .map_err(failed)?
                    .into_iter()
                    .filter(|f| {
                        s.entities.contains_key(&f.entity)
                            && f.score >= Self::threshold(&s, &f.entity)
                    })
                    .collect();
                if kept
                    .iter()
                    .any(|f| s.entities.get(&f.entity) == Some(&Action::Block))
                {
                    return Ok(blocked(self.name(), CATEGORY));
                }
                if !kept.is_empty() {
                    let vault = tokenize.then_some(cx.vault);
                    *slot = Some(
                        masked(&piece.body, &merged(kept), vault)
                            .map_err(|_| failed(DriverFailure::Error))?,
                    );
                }
            }
            if replaced.iter().all(Option::is_none) {
                return Ok(Verdict::Allow);
            }
            Ok(rewritten(cx.mode, CATEGORY, &texts, &pieces, &replaced))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
