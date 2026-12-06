//! `block_code_execution` (§8.20.11): fenced code blocks in the text are blocked or masked by
//! language and confidence. The detector counts a block by its declared tag and by every
//! language its body looks like, so neither a false tag nor mixed tokens hide code. No language
//! list means every block counts.

use futures_util::future::BoxFuture;
use litellm_domain::detect::code::{CodeBlock, canonical_language, fenced_blocks};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, EntityCount,
    GuardrailEdits, TextEdit, Verdict,
};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;

use litellm_infra_guardrails_core::config::{LOCAL_MAX_INPUT_CHARS, invalid, parse};

const MASK_PLACEHOLDER: &str = "[CODE_BLOCK_REDACTED]";
const DEFAULT_THRESHOLD: f32 = 0.5;
const CATEGORY: &str = "code_execution";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Action {
    Block,
    Mask,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    #[serde(default)]
    blocked_languages: Vec<String>,
    action: Option<Action>,
    confidence_threshold: Option<f32>,
}

struct Settings {
    languages: Vec<String>,
    action: Action,
    threshold: f32,
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    let threshold = wire.confidence_threshold.unwrap_or(DEFAULT_THRESHOLD);
    if !(0.0..=1.0).contains(&threshold) {
        return Err(invalid("confidence_threshold"));
    }
    if wire
        .blocked_languages
        .iter()
        .any(|lang| lang.trim().is_empty())
    {
        return Err(invalid("blocked_languages"));
    }
    Ok(Settings {
        languages: wire
            .blocked_languages
            .iter()
            .map(|lang| canonical_language(lang))
            .collect(),
        action: wire.action.unwrap_or(Action::Block),
        threshold,
    })
}

fn counts(settings: &Settings, block: &CodeBlock) -> bool {
    let wants = |lang: &str, confidence: f32| {
        confidence >= settings.threshold
            && (settings.languages.is_empty() || settings.languages.iter().any(|w| w == lang))
    };
    block
        .lang
        .as_deref()
        .is_some_and(|l| wants(l, block.confidence))
        || block.detected.iter().any(|(l, c)| wants(l, *c))
        || (settings.languages.is_empty() && block.confidence >= settings.threshold)
}

/// Whether the block's range ends with the line break after its closing fence, which the
/// placeholder keeps so the text after the block stays on its own line.
fn gap_end(text: &str, block: &CodeBlock) -> bool {
    text.get(block.range.clone())
        .is_some_and(|raw| raw.ends_with('\n'))
}

fn masked(text: &str, blocks: &[&CodeBlock]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for block in blocks {
        let (Some(gap), Some(_)) = (
            text.get(cursor..block.range.start),
            text.get(block.range.start..block.range.end),
        ) else {
            return MASK_PLACEHOLDER.to_owned();
        };
        out.push_str(gap);
        out.push_str(MASK_PLACEHOLDER);
        if gap_end(text, block) {
            out.push('\n');
        }
        cursor = block.range.end;
    }
    out.push_str(text.get(cursor..).unwrap_or_default());
    out
}

fn detection(blocks: &[&CodeBlock]) -> Detection {
    let mut by_language: Vec<(String, u32)> = Vec::new();
    for block in blocks {
        let lang = block.lang.clone().unwrap_or_else(|| "unknown".to_owned());
        match by_language.iter_mut().find(|(known, _)| *known == lang) {
            Some((_, count)) => *count += 1,
            None => by_language.push((lang, 1)),
        }
    }
    Detection {
        categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
        score: None,
        entities: by_language
            .into_iter()
            .filter_map(|(lang, count)| {
                Some(EntityCount {
                    entity_type: DetectionLabel::new(&lang).ok()?,
                    count,
                })
            })
            .collect(),
    }
}

#[derive(Debug, Default)]
pub struct BlockCodeExecutionDriver;

impl BlockCodeExecutionDriver {
    pub fn new() -> Self {
        Self
    }
}

impl GuardrailDriver for BlockCodeExecutionDriver {
    fn name(&self) -> &'static str {
        "block_code_execution"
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
            ..Capabilities::default()
        }
    }

    fn default_max_input_chars(&self) -> Option<usize> {
        Some(LOCAL_MAX_INPUT_CHARS)
    }

    /// Runs inside the gateway; no vendor is called (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::InProcess)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let settings = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let found: Vec<(&litellm_domain::guardrails::input::TextRef, Vec<CodeBlock>)> = cx
                .input
                .texts
                .iter()
                .map(|text| (text, fenced_blocks(&text.text)))
                .collect();
            let hits: Vec<&CodeBlock> = found
                .iter()
                .flat_map(|(_, blocks)| blocks.iter())
                .filter(|block| counts(&settings, block))
                .collect();
            if hits.is_empty() {
                return Ok(Verdict::Allow);
            }
            let report = detection(&hits);
            let may_edit = matches!(cx.mode, Mode::PreCall | Mode::PostCall);
            match (settings.action, may_edit) {
                (Action::Mask, true) => {
                    let texts = found
                        .iter()
                        .filter_map(|(text, blocks)| {
                            let own: Vec<&CodeBlock> =
                                blocks.iter().filter(|b| counts(&settings, b)).collect();
                            (!own.is_empty()).then(|| TextEdit {
                                path: text.path.clone(),
                                span: None,
                                replacement: masked(&text.text, &own),
                            })
                        })
                        .collect();
                    Ok(Verdict::Modify(GuardrailEdits {
                        texts,
                        ..GuardrailEdits::default()
                    }))
                }
                (Action::Mask, false) => Ok(Verdict::Flag(report)),
                (Action::Block, _) => Ok(Verdict::Block(Blocked {
                    guardrail: self.name().to_owned(),
                    reason: "executable code is not allowed in this request".to_owned(),
                    categories: report.categories.clone(),
                    detection: Some(report),
                    presentation: BlockPresentation::Error {
                        status: BlockStatus::BadRequest,
                    },
                })),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
