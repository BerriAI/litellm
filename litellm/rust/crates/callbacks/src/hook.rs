//! The hook table: each hook, the event that says which variant of it fired, and what a
//! subscription may write and return there, pinned against `contract.json` on both sides.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use strum::VariantArray;

use crate::field::{Field, FieldSet};

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Hook {
    PreCall = 0,
    PreRoute = 1,
    FilterDeployments = 2,
    PromptResolve = 3,
    PreDeploymentCall = 4,
    DuringCall = 5,
    PostDeploymentCall = 6,
    PostCall = 7,
    StreamChunk = 8,
    ResponseHeaders = 9,
    LogPrepare = 10,
    LifecycleEvent = 11,
    ListModels = 12,
    McpToolResult = 13,
}

/// How the call or deployment attempt ended, for [`Hook::PostCall`] and [`Hook::PostDeploymentCall`].
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum CallOutcome {
    Success,
    Failure,
}

/// What happened, for [`Hook::LifecycleEvent`].
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleKind {
    ProviderRequestSent,
    ProviderResponseReceived,
    AttemptEnded,
    CallEnded,
    RouterEvent,
    AuditEvent,
    SuccessFallback,
    FailureFallback,
    CustomerBudget,
    BatchLineItems,
    ModelGroupRateLimitError,
}

/// Which variant of its hook fired. Only the hooks with a [`FilterKind`] fire one, and the
/// hook says which of the two it is, so it crosses the wire as the bare name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HookEvent {
    Outcome(CallOutcome),
    Lifecycle(LifecycleKind),
}

impl HookEvent {
    pub const SUCCESS: Self = Self::Outcome(CallOutcome::Success);
    pub const FAILURE: Self = Self::Outcome(CallOutcome::Failure);
    pub const ATTEMPT_ENDED: Self = Self::Lifecycle(LifecycleKind::AttemptEnded);
}

/// The filter a hook's subscriptions may narrow it with.
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum FilterKind {
    On,
    Kinds,
}

/// A subscription's filter: the events of its hook it runs on.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Filter {
    On(CallOutcome),
    Kinds(BTreeSet<LifecycleKind>),
}

impl Filter {
    pub fn kinds(kinds: &[LifecycleKind]) -> Self {
        Self::Kinds(kinds.iter().copied().collect())
    }

    pub const fn kind(&self) -> FilterKind {
        match self {
            Self::On(_) => FilterKind::On,
            Self::Kinds(_) => FilterKind::Kinds,
        }
    }

    pub fn matches(&self, event: HookEvent) -> bool {
        match (self, event) {
            (Self::On(outcome), HookEvent::Outcome(fired)) => *outcome == fired,
            (Self::Kinds(kinds), HookEvent::Lifecycle(fired)) => kinds.contains(&fired),
            _ => false,
        }
    }

    /// Whether some event passes both filters. No filter passes every event.
    pub fn overlaps(left: Option<&Self>, right: Option<&Self>) -> bool {
        match (left, right) {
            (Some(Self::On(left)), Some(Self::On(right))) => left == right,
            (Some(Self::Kinds(left)), Some(Self::Kinds(right))) => !left.is_disjoint(right),
            (Some(_), Some(_)) => false,
            _ => true,
        }
    }
}

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    Serialize,
    Deserialize,
    strum::VariantArray,
)]
#[serde(rename_all = "snake_case")]
pub enum OutcomeKind {
    Abort,
    Respond,
    Reroute,
}

const NONE: &[OutcomeKind] = &[];
const ABORT: &[OutcomeKind] = &[OutcomeKind::Abort];
const ABORT_OR_RESPOND: &[OutcomeKind] = &[OutcomeKind::Abort, OutcomeKind::Respond];
const ANY: &[OutcomeKind] = &[
    OutcomeKind::Abort,
    OutcomeKind::Respond,
    OutcomeKind::Reroute,
];

const SUCCESS: Option<HookEvent> = Some(HookEvent::SUCCESS);
const FAILURE: Option<HookEvent> = Some(HookEvent::FAILURE);
const ATTEMPT_ENDED: Option<HookEvent> = Some(HookEvent::ATTEMPT_ENDED);

impl Hook {
    pub const fn bit(self) -> u8 {
        self as u8
    }

    pub const fn request_path(self) -> bool {
        !matches!(self, Self::LogPrepare | Self::LifecycleEvent)
    }

    pub const fn subscribable(self) -> bool {
        !matches!(self, Self::StreamChunk)
    }

    pub const fn filter_kind(self) -> Option<FilterKind> {
        match self {
            Self::PostDeploymentCall | Self::PostCall => Some(FilterKind::On),
            Self::LifecycleEvent => Some(FilterKind::Kinds),
            _ => None,
        }
    }

    /// Every event this hook fires with, none for a hook without a filter.
    pub fn events(self) -> Vec<HookEvent> {
        match self.filter_kind() {
            Some(FilterKind::On) => CallOutcome::VARIANTS
                .iter()
                .copied()
                .map(HookEvent::Outcome)
                .collect(),
            Some(FilterKind::Kinds) => LifecycleKind::VARIANTS
                .iter()
                .copied()
                .map(HookEvent::Lifecycle)
                .collect(),
            None => Vec::new(),
        }
    }

    /// Whether this hook fires with `event`: one of its own for a hook with a filter, none otherwise.
    pub fn accepts(self, event: Option<HookEvent>) -> bool {
        match event {
            Some(event) => self.events().contains(&event),
            None => self.filter_kind().is_none(),
        }
    }

    /// What a handler may write when this hook fires with `event`.
    pub const fn writable_on(self, event: Option<HookEvent>) -> FieldSet {
        match (self, event) {
            (Self::PromptResolve, _) => {
                FieldSet::of(&[Field::Messages, Field::OptionalParams, Field::Model])
            }
            (Self::PreRoute, _) => FieldSet::of(&[Field::Model, Field::Messages]),
            (Self::FilterDeployments, _) => FieldSet::of(&[Field::CandidateDeployments]),
            (Self::PreCall, _) => FieldSet::of(&[
                Field::Messages,
                Field::OptionalParams,
                Field::Metadata,
                Field::RequestHeaders,
                Field::GuardrailInfo,
                Field::Tools,
                Field::Model,
                Field::Input,
                Field::BudgetReservation,
                Field::RateLimitStatuses,
            ]),
            (Self::PreDeploymentCall, _) => {
                FieldSet::of(&[Field::ProviderRequestBody, Field::RequestHeaders])
            }
            (Self::PostDeploymentCall, SUCCESS) => FieldSet::of(&[Field::Response]),
            (Self::PostDeploymentCall, FAILURE) => FieldSet::of(&[Field::Error]),
            (Self::PostCall, SUCCESS) => FieldSet::of(&[Field::Response, Field::GuardrailInfo]),
            (Self::PostCall, FAILURE) => FieldSet::of(&[Field::Error, Field::BudgetReservation]),
            (Self::LifecycleEvent, ATTEMPT_ENDED) => FieldSet::of(&[Field::BudgetReservation]),
            (Self::ResponseHeaders, _) => FieldSet::of(&[Field::ResponseHeaders]),
            (Self::StreamChunk, _) => FieldSet::of(&[Field::StreamChunk]),
            (Self::ListModels, _) => FieldSet::of(&[Field::ModelList]),
            (Self::McpToolResult, _) => FieldSet::of(&[Field::ToolResult]),
            (Self::LogPrepare, _) => FieldSet::of(&[Field::StandardLoggingPayload]),
            (
                Self::DuringCall | Self::PostDeploymentCall | Self::PostCall | Self::LifecycleEvent,
                _,
            ) => FieldSet::EMPTY,
        }
    }

    /// What a handler may return when this hook fires with `event`.
    pub const fn outcomes_on(self, event: Option<HookEvent>) -> &'static [OutcomeKind] {
        match (self, event) {
            (Self::PostDeploymentCall | Self::PostCall, SUCCESS)
            | (
                Self::PromptResolve
                | Self::PreRoute
                | Self::DuringCall
                | Self::PreDeploymentCall
                | Self::McpToolResult,
                _,
            ) => ABORT_OR_RESPOND,
            (
                Self::FilterDeployments
                | Self::PostDeploymentCall
                | Self::PostCall
                | Self::StreamChunk
                | Self::ListModels,
                _,
            ) => ABORT,
            (Self::PreCall, _) => ANY,
            (Self::ResponseHeaders | Self::LogPrepare | Self::LifecycleEvent, _) => NONE,
        }
    }

    fn matched(self, filter: Option<&Filter>) -> Vec<Option<HookEvent>> {
        if self.filter_kind().is_none() {
            return vec![None];
        }
        self.events()
            .into_iter()
            .filter(|event| filter.is_none_or(|filter| filter.matches(*event)))
            .map(Some)
            .collect()
    }

    /// What a subscription with `filter` may write: what every event it runs on allows.
    pub fn writable_for(self, filter: Option<&Filter>) -> FieldSet {
        self.matched(filter)
            .into_iter()
            .map(|event| self.writable_on(event))
            .reduce(FieldSet::intersection)
            .unwrap_or(FieldSet::EMPTY)
    }

    /// What a subscription with `filter` may return: what every event it runs on allows.
    pub fn outcomes_for(self, filter: Option<&Filter>) -> Vec<OutcomeKind> {
        let matched = self.matched(filter);
        OutcomeKind::VARIANTS
            .iter()
            .copied()
            .filter(|outcome| {
                !matched.is_empty()
                    && matched
                        .iter()
                        .all(|event| self.outcomes_on(*event).contains(outcome))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::outcome(HookEvent::Outcome(CallOutcome::Failure), json!("failure"))]
    #[case::lifecycle(HookEvent::Lifecycle(LifecycleKind::AttemptEnded), json!("attempt_ended"))]
    fn an_event_crosses_the_wire_as_its_bare_name(
        #[case] event: HookEvent,
        #[case] wire: serde_json::Value,
    ) {
        assert_eq!(serde_json::to_value(event).unwrap(), wire);
        assert_eq!(serde_json::from_value::<HookEvent>(wire).unwrap(), event);
    }

    #[rstest]
    #[case::outcome_on_post_call(
        Hook::PostCall,
        Some(HookEvent::Outcome(CallOutcome::Success)),
        true
    )]
    #[case::kind_on_lifecycle(
        Hook::LifecycleEvent,
        Some(HookEvent::Lifecycle(LifecycleKind::RouterEvent)),
        true
    )]
    #[case::nothing_on_pre_call(Hook::PreCall, None, true)]
    #[case::nothing_on_post_call(Hook::PostCall, None, false)]
    #[case::kind_on_post_call(
        Hook::PostCall,
        Some(HookEvent::Lifecycle(LifecycleKind::AttemptEnded)),
        false
    )]
    #[case::outcome_on_pre_call(
        Hook::PreCall,
        Some(HookEvent::Outcome(CallOutcome::Failure)),
        false
    )]
    fn a_hook_accepts_only_its_own_events(
        #[case] hook: Hook,
        #[case] event: Option<HookEvent>,
        #[case] accepted: bool,
    ) {
        assert_eq!(hook.accepts(event), accepted);
    }

    #[rstest]
    #[case::success(
        Some(Filter::On(CallOutcome::Success)),
        FieldSet::of(&[Field::Response, Field::GuardrailInfo]),
        vec![OutcomeKind::Abort, OutcomeKind::Respond]
    )]
    #[case::failure(
        Some(Filter::On(CallOutcome::Failure)),
        FieldSet::of(&[Field::Error, Field::BudgetReservation]),
        vec![OutcomeKind::Abort]
    )]
    #[case::unfiltered(None, FieldSet::EMPTY, vec![OutcomeKind::Abort])]
    fn post_call_allows_what_every_matched_outcome_allows(
        #[case] filter: Option<Filter>,
        #[case] writes: FieldSet,
        #[case] outcomes: Vec<OutcomeKind>,
    ) {
        assert_eq!(Hook::PostCall.writable_for(filter.as_ref()), writes);
        assert_eq!(Hook::PostCall.outcomes_for(filter.as_ref()), outcomes);
    }

    #[rstest]
    #[case::attempt_ended_alone(
        Filter::kinds(&[LifecycleKind::AttemptEnded]),
        FieldSet::of(&[Field::BudgetReservation])
    )]
    #[case::attempt_ended_with_another(
        Filter::kinds(&[LifecycleKind::AttemptEnded, LifecycleKind::CallEnded]),
        FieldSet::EMPTY
    )]
    fn a_kinds_filter_writes_what_all_its_kinds_allow(
        #[case] filter: Filter,
        #[case] writes: FieldSet,
    ) {
        assert_eq!(Hook::LifecycleEvent.writable_for(Some(&filter)), writes);
    }

    #[rstest]
    #[case::same_outcome(
        Some(Filter::On(CallOutcome::Success)),
        Some(Filter::On(CallOutcome::Success)),
        true
    )]
    #[case::other_outcome(
        Some(Filter::On(CallOutcome::Success)),
        Some(Filter::On(CallOutcome::Failure)),
        false
    )]
    #[case::unfiltered(None, Some(Filter::On(CallOutcome::Failure)), true)]
    #[case::shared_kind(
        Some(Filter::kinds(&[LifecycleKind::AttemptEnded, LifecycleKind::CallEnded])),
        Some(Filter::kinds(&[LifecycleKind::CallEnded])),
        true
    )]
    #[case::disjoint_kinds(
        Some(Filter::kinds(&[LifecycleKind::AttemptEnded])),
        Some(Filter::kinds(&[LifecycleKind::CallEnded])),
        false
    )]
    fn filters_overlap_when_some_event_passes_both(
        #[case] left: Option<Filter>,
        #[case] right: Option<Filter>,
        #[case] overlaps: bool,
    ) {
        assert_eq!(Filter::overlaps(left.as_ref(), right.as_ref()), overlaps);
    }
}
