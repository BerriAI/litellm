//! The cache marks providers read with the rules their docs state, and the limits a model's cost
//! map entry states for them.

use litellm_cost::price::{CacheTtl, Meter, Prices};
use litellm_model_catalog::Model;

use super::{
    lifetime::{Lifetime, Lifetimes},
    prompt::Section,
    rules::Rule,
};

const TOOL_CACHE_POINT: &str = "supports_bedrock_tool_cache_point";

/// A cache mark a provider reads, which sets what a breakpoint limit counts and what else it
/// refuses a prompt over. The provider serving a call picks it, not the request format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::VariantArray)]
pub enum MarkFormat {
    /// Anthropic's `cache_control`, read by the Anthropic API, Bedrock InvokeModel, Vertex AI and
    /// Foundry. Automatic caching takes one of the breakpoints.
    CacheControl,
    /// Bedrock Converse's `cachePoint` block.
    CachePoint,
    /// OpenAI's `prompt_cache_breakpoint`. The implicit mode's own breakpoint takes one of the
    /// writes.
    PromptCacheBreakpoint,
}

/// What a breakpoint limit counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Counted {
    Breakpoints,
    /// Writes, not marks. A mark over an already cached prefix writes nothing, so counting marks
    /// never lets a request past this limit.
    CacheWrites,
}

/// The sections of a prompt that take a cache mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sections {
    pub tools: bool,
    pub system: bool,
    pub messages: bool,
}

impl Sections {
    pub const ALL: Self = Self {
        tools: true,
        system: true,
        messages: true,
    };

    pub(super) const fn takes(self, section: Section) -> bool {
        match section {
            Section::Tools => self.tools,
            Section::System => self.system,
            Section::Message(_) => self.messages,
        }
    }
}

impl MarkFormat {
    pub const fn counted(self) -> Counted {
        match self {
            Self::CacheControl | Self::CachePoint => Counted::Breakpoints,
            Self::PromptCacheBreakpoint => Counted::CacheWrites,
        }
    }

    /// The sections the mark is written on. OpenAI puts `prompt_cache_breakpoint` on the content
    /// parts of input messages, and neither top-level `instructions` nor a tool takes one.
    pub const fn sections(self) -> Sections {
        match self {
            Self::CacheControl | Self::CachePoint => Sections::ALL,
            Self::PromptCacheBreakpoint => Sections {
                tools: false,
                system: false,
                messages: true,
            },
        }
    }

    pub(super) const fn rules(self) -> &'static [Rule] {
        match self {
            Self::CacheControl => &[
                Rule::WithinBreakpointLimit,
                Rule::LongerTtlFirst,
                Rule::AutomaticMatchesItsBlock,
                Rule::SectionTakesMarks,
            ],
            Self::CachePoint => &[
                Rule::WithinBreakpointLimit,
                Rule::LongerTtlFirst,
                Rule::SectionTakesMarks,
            ],
            Self::PromptCacheBreakpoint => &[Rule::WithinBreakpointLimit, Rule::SectionTakesMarks],
        }
    }
}

/// What a model's cost map entry states about its breakpoints. A model whose entry states
/// nothing takes what `cache_control` documents: four breakpoints, in any section, that live five
/// minutes or an hour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheLimits {
    pub most_marks: usize,
    pub sections: Sections,
    pub lifetimes: Lifetimes,
}

impl Default for CacheLimits {
    fn default() -> Self {
        Self {
            most_marks: 4,
            sections: Sections::ALL,
            lifetimes: Lifetimes {
                default: Lifetime::FiveMinutes,
                longer: Some(Lifetime::OneHour),
            },
        }
    }
}

/// The lifetimes a `cache_control` mark takes on a row that prices a cache write: five minutes,
/// and an hour where the row prices that write. `None` for a row that prices no cache write.
fn cache_control_lifetimes(prices: &Prices) -> Option<Lifetimes> {
    let priced: Vec<CacheTtl> = prices
        .iter()
        .filter_map(|(price, _)| match &price.meter {
            Meter::CacheWrite { ttl, .. } => Some(*ttl),
            _ => None,
        })
        .collect();
    (!priced.is_empty()).then(|| Lifetimes {
        default: Lifetime::FiveMinutes,
        longer: priced
            .contains(&CacheTtl::OneHour)
            .then_some(Lifetime::OneHour),
    })
}

impl From<&Model> for CacheLimits {
    /// What `model` states, the documented limits where it states nothing.
    fn from(model: &Model) -> Self {
        let documented = Self::default();
        Self {
            most_marks: model
                .attributes
                .prompt_cache_max_breakpoints
                .and_then(|most| usize::try_from(most).ok())
                .unwrap_or(documented.most_marks),
            sections: Sections {
                tools: model
                    .capabilities
                    .get(TOOL_CACHE_POINT)
                    .copied()
                    .unwrap_or(documented.sections.tools),
                ..documented.sections
            },
            lifetimes: cache_control_lifetimes(&model.prices).unwrap_or(documented.lifetimes),
        }
    }
}

/// The mark a call writes and the limits of the model it reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CacheModel {
    pub(super) format: MarkFormat,
    pub(super) limits: CacheLimits,
}

impl CacheModel {
    /// Whether a mark may sit in `section`: the format writes one there and the model takes it.
    pub(super) const fn takes(self, section: Section) -> bool {
        self.format.sections().takes(section) && self.limits.sections.takes(section)
    }
}

impl From<MarkFormat> for CacheModel {
    fn from(format: MarkFormat) -> Self {
        Self {
            format,
            limits: CacheLimits::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use litellm_model_catalog::Model;
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::{CacheLimits, Sections};
    use crate::prompt_cache::Lifetimes;

    /// The Bedrock prompt caching guide's model table, read 2026-12-03, lists four checkpoints for
    /// every model and no tool checkpoints for Nova. Read 2026-12-04, it lists five minutes alone
    /// for Nova, whose rows price no hour write, and an hour for the Claude rows that price one.
    /// No `cache_control` takes the twelve hours an OpenAI row prices.
    #[rstest]
    #[case::nothing_stated(json!({}), CacheLimits::default())]
    #[case::fewer_marks(json!({"prompt_cache_max_breakpoints": 2}), CacheLimits { most_marks: 2, ..CacheLimits::default() })]
    #[case::no_tool_marks(json!({"supports_bedrock_tool_cache_point": false}), CacheLimits { sections: Sections { tools: false, ..Sections::ALL }, ..CacheLimits::default() })]
    #[case::a_free_write_and_no_hour_write(json!({"cache_creation_input_token_cost": 0.0}), CacheLimits { lifetimes: Lifetimes::FIVE_MINUTES_ALONE, ..CacheLimits::default() })]
    #[case::an_hour_write(json!({"cache_creation_input_token_cost": 1e-6, "cache_creation_input_token_cost_above_1hr": 2e-6}), CacheLimits::default())]
    #[case::a_twelve_hour_write(json!({"cache_creation_input_token_cost": 1e-6, "cache_creation_input_token_cost_above_12hr": 2e-6}), CacheLimits { lifetimes: Lifetimes::FIVE_MINUTES_ALONE, ..CacheLimits::default() })]
    #[case::a_read_price_and_no_write_price(json!({"cache_read_input_token_cost": 1e-7}), CacheLimits::default())]
    fn limits_are_what_the_model_states(#[case] stated: Value, #[case] limits: CacheLimits) {
        let Value::Object(stated) = stated else {
            panic!("case fields are an object")
        };
        let row = [("litellm_provider".to_owned(), json!("bedrock"))]
            .into_iter()
            .chain(stated)
            .collect();

        assert_eq!(
            CacheLimits::from(&Model::from_fields(&row).unwrap()),
            limits
        );
    }
}
