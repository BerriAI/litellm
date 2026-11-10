//! The recording plan (plan Task 33, adr_010 §2): which `(provider, family, mode)` cells the
//! record-mode live cases drive, and how many distinct samples each must produce. The cells the
//! gate requires are derived from the 15 sample provider rows of appendix A.1 in the design, and
//! `cells_cover_minimums` fails on any cell the plan lacks or under-fills.
//!
//! Counts that need the pinned catalog (meter coverage, tier coverage) or the gateway error table
//! (§6.5 rows) cannot be derived offline. They enter the release report's `N_min` at release time,
//! so the floor computed here is a lower bound.

use std::collections::{BTreeMap, BTreeSet};

use litellm_test_suite::workspace_root;

const DESIGN: &str = "docs/superpowers/specs/2026-10-31-rust-rewrite-design.md";

const SAMPLE_PROVIDERS: [&str; 15] = [
    "openai",
    "azure",
    "azure_ai",
    "anthropic",
    "bedrock",
    "vertex_ai",
    "gemini",
    "mistral",
    "cohere",
    "deepseek",
    "xai",
    "groq",
    "fireworks_ai",
    "together_ai",
    "ollama",
];

const RESPONSES_TARGETS: [&str; 3] = ["openai", "azure", "xai"];

const COUNT_TOKENS_NATIVE: [&str; 4] = ["anthropic", "bedrock", "vertex_ai", "azure_ai"];

const SUCCESS_MIN_SAMPLE_PROVIDER: u32 = 10;
const STREAM_TRUNCATIONS_MIN: u32 = 2;
const BRIDGES: u32 = 18;
const BRIDGE_SUCCESSES_PER_MODE: u32 = 2;
const STREAM_MODES: u32 = 2;
const ROUTING_PATTERNS: u32 = 6;
const CLIENT_PROTOCOLS: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Family {
    Chat,
    Msg,
    Resp,
    Tc,
    Emb,
    Ct,
}

impl Family {
    fn parse(token: &str) -> Option<Self> {
        match token {
            "chat" => Some(Self::Chat),
            "msg" => Some(Self::Msg),
            "resp" => Some(Self::Resp),
            "tc" => Some(Self::Tc),
            "emb" => Some(Self::Emb),
            "ct" => Some(Self::Ct),
            _ => None,
        }
    }

    const fn streams(self) -> bool {
        matches!(self, Self::Chat | Self::Msg | Self::Resp | Self::Tc)
    }

    const fn token_metered(self) -> bool {
        !matches!(self, Self::Ct)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Mode {
    NonStream,
    Stream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ErrorClass {
    Auth,
    InvalidRequest,
    ModelNotFound,
    ContextWindow,
}

const REQUEST_ERRORS: [ErrorClass; 3] = [
    ErrorClass::Auth,
    ErrorClass::InvalidRequest,
    ErrorClass::ModelNotFound,
];
const METERED_ERRORS: [ErrorClass; 4] = [
    ErrorClass::Auth,
    ErrorClass::InvalidRequest,
    ErrorClass::ModelNotFound,
    ErrorClass::ContextWindow,
];

/// One cell of the plan: the live case for it records `successes` distinct success requests and
/// one request per class in `errors`. Stream cells also derive `truncations` samples from their
/// own recordings (adr_010 §2, no new upstream call).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanCell {
    pub provider: &'static str,
    pub family: Family,
    pub mode: Mode,
    pub successes: u32,
    pub errors: &'static [ErrorClass],
    pub truncations: u32,
}

const fn non_stream(provider: &'static str, family: Family) -> PlanCell {
    PlanCell {
        provider,
        family,
        mode: Mode::NonStream,
        successes: SUCCESS_MIN_SAMPLE_PROVIDER,
        errors: if family.token_metered() {
            &METERED_ERRORS
        } else {
            &REQUEST_ERRORS
        },
        truncations: 0,
    }
}

const fn stream(provider: &'static str, family: Family) -> PlanCell {
    PlanCell {
        provider,
        family,
        mode: Mode::Stream,
        successes: SUCCESS_MIN_SAMPLE_PROVIDER,
        errors: &[],
        truncations: STREAM_TRUNCATIONS_MIN,
    }
}

/// Cross-cutting recordings that are not provider cells.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanGroup {
    pub name: &'static str,
    pub samples: u32,
}

pub(crate) const GROUPS: [PlanGroup; 2] = [
    PlanGroup {
        name: "bridge_successes",
        samples: BRIDGES * BRIDGE_SUCCESSES_PER_MODE * STREAM_MODES,
    },
    PlanGroup {
        name: "routing_patterns",
        samples: ROUTING_PATTERNS * CLIENT_PROTOCOLS,
    },
];

use Family::{Chat, Ct, Emb, Msg, Resp, Tc};

pub(crate) const CELLS: [PlanCell; 73] = [
    non_stream("openai", Chat),
    stream("openai", Chat),
    non_stream("openai", Resp),
    stream("openai", Resp),
    non_stream("openai", Tc),
    stream("openai", Tc),
    non_stream("openai", Emb),
    non_stream("azure", Chat),
    stream("azure", Chat),
    non_stream("azure", Resp),
    stream("azure", Resp),
    non_stream("azure", Tc),
    stream("azure", Tc),
    non_stream("azure", Emb),
    non_stream("azure_ai", Chat),
    stream("azure_ai", Chat),
    non_stream("azure_ai", Msg),
    stream("azure_ai", Msg),
    non_stream("azure_ai", Ct),
    non_stream("azure_ai", Emb),
    non_stream("anthropic", Msg),
    stream("anthropic", Msg),
    non_stream("anthropic", Chat),
    stream("anthropic", Chat),
    non_stream("anthropic", Tc),
    stream("anthropic", Tc),
    non_stream("anthropic", Ct),
    non_stream("bedrock", Chat),
    stream("bedrock", Chat),
    non_stream("bedrock", Msg),
    stream("bedrock", Msg),
    non_stream("bedrock", Ct),
    non_stream("bedrock", Emb),
    non_stream("vertex_ai", Chat),
    stream("vertex_ai", Chat),
    non_stream("vertex_ai", Msg),
    stream("vertex_ai", Msg),
    non_stream("vertex_ai", Ct),
    non_stream("vertex_ai", Emb),
    non_stream("gemini", Chat),
    stream("gemini", Chat),
    non_stream("gemini", Emb),
    non_stream("mistral", Chat),
    stream("mistral", Chat),
    non_stream("mistral", Emb),
    non_stream("cohere", Chat),
    stream("cohere", Chat),
    non_stream("cohere", Emb),
    non_stream("deepseek", Chat),
    stream("deepseek", Chat),
    non_stream("deepseek", Msg),
    stream("deepseek", Msg),
    non_stream("xai", Chat),
    stream("xai", Chat),
    non_stream("xai", Resp),
    stream("xai", Resp),
    non_stream("groq", Chat),
    stream("groq", Chat),
    non_stream("fireworks_ai", Chat),
    stream("fireworks_ai", Chat),
    non_stream("fireworks_ai", Tc),
    stream("fireworks_ai", Tc),
    non_stream("fireworks_ai", Emb),
    non_stream("together_ai", Chat),
    stream("together_ai", Chat),
    non_stream("together_ai", Tc),
    stream("together_ai", Tc),
    non_stream("together_ai", Emb),
    non_stream("ollama", Chat),
    stream("ollama", Chat),
    non_stream("ollama", Tc),
    stream("ollama", Tc),
    non_stream("ollama", Emb),
];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct CellKey {
    pub provider: String,
    pub family: Family,
    pub mode: Mode,
}

impl CellKey {
    fn show(&self) -> String {
        format!("{}/{:?}/{:?}", self.provider, self.family, self.mode)
    }
}

fn strip_parentheses(text: &str) -> String {
    let mut depth = 0u32;
    let mut out = String::new();
    for c in text.chars() {
        match c {
            '(' | '（' => depth += 1,
            ')' | '）' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

fn native_endpoints(design: &str, provider: &str) -> Result<BTreeSet<Family>, String> {
    let prefix = format!("| `{provider}` |");
    let row = design
        .lines()
        .find(|line| line.starts_with(&prefix))
        .ok_or_else(|| format!("appendix A.1 has no row for `{provider}`"))?;
    let column = row
        .split('|')
        .nth(3)
        .ok_or_else(|| format!("appendix A.1 row for `{provider}` has no endpoint column"))?;
    Ok(strip_parentheses(column)
        .split([',', '，'])
        .filter_map(|token| Family::parse(token.trim()))
        .collect())
}

/// The cells the gate requires: for each sample provider, its native endpoints intersected with
/// the Call endpoints {chat, msg, tc, emb, ct}, plus resp for the Responses bridge targets (plan
/// D14), minus ct where the provider has no native free countTokens (design 7.3.8), times the modes the family can run in.
pub(crate) fn derive_cells(design: &str) -> Result<BTreeSet<CellKey>, String> {
    let mut cells = BTreeSet::new();
    for provider in SAMPLE_PROVIDERS {
        let native = native_endpoints(design, provider)?;
        for family in native {
            if family == Resp && !RESPONSES_TARGETS.contains(&provider) {
                continue;
            }
            if family == Ct && !COUNT_TOKENS_NATIVE.contains(&provider) {
                continue;
            }
            let modes: &[Mode] = if family.streams() {
                &[Mode::NonStream, Mode::Stream]
            } else {
                &[Mode::NonStream]
            };
            for mode in modes {
                cells.insert(CellKey {
                    provider: provider.to_owned(),
                    family,
                    mode: *mode,
                });
            }
        }
    }
    Ok(cells)
}

/// Lower bound of `N_min` (adr_010 §2) from what is derivable offline: success samples, required
/// error classes per `(provider, family)`, and stream truncations. Everything here belongs to the
/// 15 sample providers, so every success floor is 10.
pub(crate) fn n_min_floor(cells: &BTreeSet<CellKey>) -> u32 {
    let successes = u32::try_from(cells.len()).unwrap_or(u32::MAX) * SUCCESS_MIN_SAMPLE_PROVIDER;
    let streams = cells.iter().filter(|c| c.mode == Mode::Stream).count();
    let truncations = u32::try_from(streams).unwrap_or(u32::MAX) * STREAM_TRUNCATIONS_MIN;
    let pairs: BTreeSet<(&str, Family)> = cells
        .iter()
        .map(|c| (c.provider.as_str(), c.family))
        .collect();
    let errors: u32 = pairs
        .iter()
        .map(|(_, family)| required_errors(*family).len() as u32)
        .sum();
    successes + errors + truncations + groups_floor()
}

fn required_errors(family: Family) -> &'static [ErrorClass] {
    if family.token_metered() {
        &METERED_ERRORS
    } else {
        &REQUEST_ERRORS
    }
}

fn groups_floor() -> u32 {
    BRIDGES * BRIDGE_SUCCESSES_PER_MODE * STREAM_MODES + ROUTING_PATTERNS * CLIENT_PROTOCOLS
}

pub(crate) fn planned_total(cells: &[PlanCell], groups: &[PlanGroup]) -> u32 {
    let per_cell: u32 = cells
        .iter()
        .map(|c| c.successes + c.errors.len() as u32 + c.truncations)
        .sum();
    per_cell + groups.iter().map(|g| g.samples).sum::<u32>()
}

/// Every way the plan falls short of the derived cells and the adr_010 §2 minimums.
pub(crate) fn plan_problems(
    derived: &BTreeSet<CellKey>,
    cells: &[PlanCell],
    groups: &[PlanGroup],
) -> Vec<String> {
    let mut problems = Vec::new();
    let mut planned: BTreeMap<CellKey, &PlanCell> = BTreeMap::new();
    for cell in cells {
        let key = CellKey {
            provider: cell.provider.to_owned(),
            family: cell.family,
            mode: cell.mode,
        };
        if planned.insert(key.clone(), cell).is_some() {
            problems.push(format!("duplicate plan cell {}", key.show()));
        }
    }
    for key in derived {
        let Some(cell) = planned.get(key) else {
            problems.push(format!("missing cell {}", key.show()));
            continue;
        };
        if cell.successes < SUCCESS_MIN_SAMPLE_PROVIDER {
            problems.push(format!(
                "cell {} plans {} successes, needs {SUCCESS_MIN_SAMPLE_PROVIDER}",
                key.show(),
                cell.successes
            ));
        }
        if key.mode == Mode::Stream && cell.truncations < STREAM_TRUNCATIONS_MIN {
            problems.push(format!(
                "stream cell {} plans {} truncations, needs {STREAM_TRUNCATIONS_MIN}",
                key.show(),
                cell.truncations
            ));
        }
    }
    for key in planned.keys().filter(|k| !derived.contains(k)) {
        problems.push(format!("cell {} is outside the derived scope", key.show()));
    }
    problems.extend(missing_error_classes(derived, &planned));
    for (name, needed) in [
        (
            "bridge_successes",
            BRIDGES * BRIDGE_SUCCESSES_PER_MODE * STREAM_MODES,
        ),
        ("routing_patterns", ROUTING_PATTERNS * CLIENT_PROTOCOLS),
    ] {
        let have: u32 = groups
            .iter()
            .filter(|g| g.name == name)
            .map(|g| g.samples)
            .sum();
        if have < needed {
            problems.push(format!("group {name} plans {have} samples, needs {needed}"));
        }
    }
    let floor = n_min_floor(derived);
    let total = planned_total(cells, groups);
    if total < floor {
        problems.push(format!(
            "plan totals {total} samples, below the N_min floor {floor}"
        ));
    }
    problems
}

fn missing_error_classes(
    derived: &BTreeSet<CellKey>,
    planned: &BTreeMap<CellKey, &PlanCell>,
) -> Vec<String> {
    let pairs: BTreeSet<(&str, Family)> = derived
        .iter()
        .map(|c| (c.provider.as_str(), c.family))
        .collect();
    let mut problems = Vec::new();
    for (provider, family) in pairs {
        let covered: BTreeSet<ErrorClass> = planned
            .iter()
            .filter(|(k, _)| k.provider == provider && k.family == family)
            .flat_map(|(_, c)| c.errors.iter().copied())
            .collect();
        for class in required_errors(family) {
            if !covered.contains(class) {
                problems.push(format!("{provider}/{family:?} lacks error class {class:?}"));
            }
        }
    }
    problems
}

#[test]
fn cells_cover_minimums() {
    let design = std::fs::read_to_string(workspace_root().join(DESIGN)).unwrap();
    let derived = derive_cells(&design).unwrap();
    assert!(
        derived.len() >= SAMPLE_PROVIDERS.len(),
        "appendix A.1 yielded fewer cells than providers"
    );
    let problems = plan_problems(&derived, &CELLS, &GROUPS);
    assert!(
        problems.is_empty(),
        "record plan problems:\n{}",
        problems.join("\n")
    );
    eprintln!(
        "record plan: {} cells, {} planned samples, N_min floor {}",
        derived.len(),
        planned_total(&CELLS, &GROUPS),
        n_min_floor(&derived)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(provider: &str, family: Family, mode: Mode) -> CellKey {
        CellKey {
            provider: provider.to_owned(),
            family,
            mode,
        }
    }

    fn rows(overrides: &[(&str, &str)]) -> String {
        SAMPLE_PROVIDERS
            .iter()
            .map(|p| {
                let endpoints = overrides
                    .iter()
                    .find(|(name, _)| name == p)
                    .map_or("chat", |(_, e)| *e);
                format!("| `{p}` | 家族 | {endpoints} | 鉴权 | 备注 | crate | 否 | 状态 |\n")
            })
            .collect()
    }

    #[test]
    fn derive_cells_applies_scope_and_modes() {
        let design = rows(&[
            ("openai", "chat, resp, tc, emb, img, ct"),
            (
                "azure_ai",
                "chat, msg（Claude）, ct（Claude）, resp, emb（含 Cohere）",
            ),
            ("gemini", "chat, gc, int, emb, ct"),
        ]);
        let cells = derive_cells(&design).unwrap();
        assert!(cells.contains(&key("openai", Resp, Mode::Stream)));
        assert!(
            !cells
                .iter()
                .any(|c| c.provider == "openai" && c.family == Ct)
        );
        assert!(!cells.contains(&key("openai", Emb, Mode::Stream)));
        assert!(cells.contains(&key("azure_ai", Msg, Mode::Stream)));
        assert!(cells.contains(&key("azure_ai", Ct, Mode::NonStream)));
        assert!(
            !cells
                .iter()
                .any(|c| c.provider == "azure_ai" && c.family == Resp)
        );
        assert!(cells.contains(&key("gemini", Emb, Mode::NonStream)));
        assert!(
            !cells
                .iter()
                .any(|c| c.provider == "gemini" && c.family == Ct)
        );
        assert!(!cells.contains(&key("gemini", Msg, Mode::NonStream)));
    }

    #[test]
    fn derive_cells_fails_on_a_missing_provider_row() {
        let design = rows(&[]).replace("| `groq` |", "| `groq_x` |");
        let err = derive_cells(&design).unwrap_err();
        assert!(err.contains("groq"), "{err}");
    }

    #[test]
    fn n_min_floor_counts_each_part() {
        let cells: BTreeSet<CellKey> = [
            key("openai", Chat, Mode::NonStream),
            key("openai", Chat, Mode::Stream),
            key("anthropic", Ct, Mode::NonStream),
        ]
        .into_iter()
        .collect();
        let successes = 3 * 10;
        let errors = 4 + 3;
        let truncations = 2;
        assert_eq!(
            n_min_floor(&cells),
            successes + errors + truncations + 72 + 12
        );
    }

    fn derived_pair() -> BTreeSet<CellKey> {
        [
            key("openai", Chat, Mode::NonStream),
            key("openai", Chat, Mode::Stream),
        ]
        .into_iter()
        .collect()
    }

    fn pair_plan() -> [PlanCell; 2] {
        [non_stream("openai", Chat), stream("openai", Chat)]
    }

    #[test]
    fn complete_plan_has_no_problems() {
        assert_eq!(
            plan_problems(&derived_pair(), &pair_plan(), &GROUPS),
            Vec::<String>::new()
        );
    }

    #[test]
    fn missing_cell_is_reported() {
        let plan = [non_stream("openai", Chat)];
        let problems = plan_problems(&derived_pair(), &plan, &GROUPS);
        assert!(
            problems
                .iter()
                .any(|p| p.starts_with("missing cell openai/Chat/Stream")),
            "{problems:?}"
        );
    }

    #[test]
    fn under_filled_cell_is_reported() {
        let mut plan = pair_plan();
        plan[0].successes = 9;
        plan[1].truncations = 1;
        let problems = plan_problems(&derived_pair(), &plan, &GROUPS);
        assert!(
            problems.iter().any(|p| p.contains("plans 9 successes")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("plans 1 truncations")),
            "{problems:?}"
        );
    }

    #[test]
    fn missing_error_class_and_extra_cell_are_reported() {
        let mut plan = pair_plan();
        plan[0].errors = &REQUEST_ERRORS;
        let extra = non_stream("openai", Emb);
        let all = [plan[0], plan[1], extra];
        let problems = plan_problems(&derived_pair(), &all, &GROUPS);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("lacks error class ContextWindow")),
            "{problems:?}"
        );
        assert!(
            problems
                .iter()
                .any(|p| p.contains("openai/Emb/NonStream is outside")),
            "{problems:?}"
        );
    }

    #[test]
    fn short_group_is_reported() {
        let groups = [
            PlanGroup {
                name: "bridge_successes",
                samples: 71,
            },
            GROUPS[1],
        ];
        let problems = plan_problems(&derived_pair(), &pair_plan(), &groups);
        assert!(
            problems
                .iter()
                .any(|p| p.contains("group bridge_successes plans 71")),
            "{problems:?}"
        );
    }
}
