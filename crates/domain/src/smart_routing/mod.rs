//! Smart routing shared parts (design §8.24.1): profile configuration, tier targets, the text a
//! router classifies and the decision record.

pub mod adaptive;
pub mod baseline;
pub mod complexity;
pub mod decision;
pub mod profile;
pub mod quality;
pub mod rollup;
pub mod savings_baseline;
pub mod semantic;
pub mod shadow;
pub mod text;
pub mod tiers;

/// Where in a profile a rule was broken and which rule it was.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigIssue {
    pub path: String,
    pub code: IssueCode,
}

impl ConfigIssue {
    pub(crate) fn new(path: impl Into<String>, code: IssueCode) -> ConfigIssue {
        ConfigIssue {
            path: path.into(),
            code,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueCode {
    /// The value does not have the shape the field takes.
    Invalid,
    UnknownField,
    Missing,
    Blank,
    Duplicate,
    OutOfRange,
    TooMany,
    TooLong,
    /// The field is set but the kind or setting it belongs to is not in use.
    NotApplicable,
    /// Two settings cannot be used together.
    Conflict,
    UnknownTier,
    TierUnconfigured,
    UnknownGroup,
    /// A group the profile points at is itself a smart router group.
    NestedRouter,
    /// A construct this gateway does not implement.
    Unsupported,
}

persisted_names!(IssueCode, name, {
    Invalid => "invalid",
    UnknownField => "unknown_field",
    Missing => "missing",
    Blank => "blank",
    Duplicate => "duplicate",
    OutOfRange => "out_of_range",
    TooMany => "too_many",
    TooLong => "too_long",
    NotApplicable => "not_applicable",
    Conflict => "conflict",
    UnknownTier => "unknown_tier",
    TierUnconfigured => "tier_unconfigured",
    UnknownGroup => "unknown_group",
    NestedRouter => "nested_router",
    Unsupported => "unsupported",
});

pub(crate) fn push(issues: &mut Vec<ConfigIssue>, path: impl Into<String>, code: IssueCode) {
    issues.push(ConfigIssue::new(path, code));
}
