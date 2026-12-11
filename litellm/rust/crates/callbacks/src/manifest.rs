use serde::{Deserialize, Serialize};

use crate::{
    field::{DERIVED_ONLY, Field, FieldSet},
    hook::{CallOutcome, Filter, Hook, HookEvent, LifecycleKind},
    verdict::Verdict,
};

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
pub enum Activation {
    Required,
    DefaultOn,
    OptIn,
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
pub enum OptOutBy {
    Admin,
    Caller,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selection {
    pub name: String,
    pub aliases: Vec<String>,
    pub activation: Activation,
    pub opt_out_by: Vec<OptOutBy>,
    pub honors_no_log: bool,
}

impl Selection {
    pub fn with_name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            aliases: Vec::new(),
            activation: Activation::DefaultOn,
            opt_out_by: vec![OptOutBy::Admin],
            honors_no_log: false,
        }
    }

    fn caller_can_remove(&self) -> bool {
        self.honors_no_log || self.opt_out_by.contains(&OptOutBy::Caller)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subscription {
    pub hook: Hook,
    pub filter: Option<Filter>,
    pub reads: FieldSet,
    pub writes: FieldSet,
    pub may_abort: bool,
    pub parallel: bool,
    pub awaited: bool,
    pub activation: Option<Activation>,
}

impl Subscription {
    pub const fn on(hook: Hook) -> Self {
        Self {
            hook,
            filter: None,
            reads: FieldSet::EMPTY,
            writes: FieldSet::EMPTY,
            may_abort: false,
            parallel: false,
            awaited: false,
            activation: None,
        }
    }

    /// A subscription to `hook` that runs only when it fires with `filter`'s events.
    pub fn filtered(hook: Hook, filter: Filter) -> Self {
        Self {
            filter: Some(filter),
            ..Self::on(hook)
        }
    }

    /// A subscription to `hook` that runs only when the call ended with `outcome`.
    pub fn on_outcome(hook: Hook, outcome: CallOutcome) -> Self {
        Self::filtered(hook, Filter::On(outcome))
    }

    /// A subscription to [`Hook::LifecycleEvent`] that runs only on `kinds`.
    pub fn on_kinds(kinds: &[LifecycleKind]) -> Self {
        Self::filtered(Hook::LifecycleEvent, Filter::kinds(kinds))
    }

    /// Whether this subscription runs when its hook fires with `event`.
    pub fn matches(&self, event: Option<HookEvent>) -> bool {
        match (&self.filter, event) {
            (None, _) => true,
            (Some(filter), Some(event)) => filter.matches(event),
            (Some(_), None) => false,
        }
    }

    pub const fn blocking(&self) -> bool {
        !self.writes.is_empty() || self.may_abort
    }

    /// Holds a handler to what it declared, as the proxy's `Enforced` policy does: a patch stays
    /// inside `writes`, and only `may_abort` aborts.
    pub fn check(&self, verdict: &Verdict) -> Result<(), Violation> {
        match verdict {
            Verdict::Patch(patch) => {
                let undeclared = patch.fields().difference(self.writes);
                if undeclared.is_empty() {
                    Ok(())
                } else {
                    Err(Violation::Writes(undeclared))
                }
            }
            Verdict::Abort(_) if self.may_abort => Ok(()),
            Verdict::Abort(_) => Err(Violation::Abort),
        }
    }

    fn problem(&self) -> Option<SubscriptionProblem> {
        if !self.hook.subscribable() {
            return Some(SubscriptionProblem::NotSubscribable);
        }
        if let Some(filter) = &self.filter {
            if self.hook.filter_kind() != Some(filter.kind()) {
                return Some(SubscriptionProblem::Filter(filter.clone()));
            }
            if matches!(filter, Filter::Kinds(kinds) if kinds.is_empty()) {
                return Some(SubscriptionProblem::NoKinds);
            }
        }
        let derived = self.writes.intersection(DERIVED_ONLY);
        if !derived.is_empty() {
            return Some(SubscriptionProblem::DerivedWrite(derived));
        }
        let filter = self.filter.as_ref();
        let forbidden = self.writes.difference(self.hook.writable_for(filter));
        if !forbidden.is_empty() {
            return Some(SubscriptionProblem::Writes(forbidden));
        }
        if self.may_abort && self.hook.outcomes_for(filter).is_empty() {
            return Some(SubscriptionProblem::NoOutcome);
        }
        if self.awaited && self.blocking() {
            return Some(SubscriptionProblem::AwaitedBlocks);
        }
        if self.parallel && (!self.writes.is_empty() || !self.may_abort) {
            return Some(SubscriptionProblem::ParallelNotAbortOnly);
        }
        None
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub selection: Selection,
    pub subscriptions: Vec<Subscription>,
    pub has_request_state: bool,
}

/// What a handler returned that its subscription never declared.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Violation {
    #[error("patched {:?} outside its declared writes", Vec::<Field>::from(*.0))]
    Writes(FieldSet),
    #[error("aborted without may_abort")]
    Abort,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SubscriptionProblem {
    #[error("this hook point has no V2 subscription support yet")]
    NotSubscribable,
    #[error("filters by {0:?}, which this hook point does not take")]
    Filter(Filter),
    #[error("filters by an empty set of kinds, so it never runs")]
    NoKinds,
    #[error("writes {0:?}, which are derived from the hook's arguments and never writable")]
    DerivedWrite(FieldSet),
    #[error("writes {0:?}, which this hook point cannot apply")]
    Writes(FieldSet),
    #[error("may_abort is set, but this hook point allows no outcome")]
    NoOutcome,
    #[error("an awaited subscription must neither write nor abort")]
    AwaitedBlocks,
    #[error("parallel is only for subscriptions that may abort and write nothing")]
    ParallelNotAbortOnly,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    #[error("{name} on {hook:?}: {problem}")]
    Subscription {
        name: String,
        hook: Hook,
        problem: SubscriptionProblem,
    },
    #[error("{name} declares handlers for {hook:?} whose filters overlap")]
    Overlap { name: String, hook: Hook },
    #[error("{0} writes or may abort, so neither no-log nor a caller opt-out may remove it")]
    Removable(String),
    #[error(
        "{name} selects by {selector:?}, which is not lowercase, so no opt-out list can name it"
    )]
    NotLowercase { name: String, selector: String },
}

impl Manifest {
    /// The subscription that runs when `hook` fires with `event`, of which there is at most one.
    pub fn subscription(&self, hook: Hook, event: Option<HookEvent>) -> Option<&Subscription> {
        self.subscriptions
            .iter()
            .find(|subscription| subscription.hook == hook && subscription.matches(event))
    }

    pub fn validate(&self) -> Result<(), ManifestError> {
        let name = &self.selection.name;
        if let Some(selector) = std::iter::once(name)
            .chain(&self.selection.aliases)
            .find(|selector| selector.to_lowercase() != **selector)
        {
            return Err(ManifestError::NotLowercase {
                name: name.clone(),
                selector: selector.clone(),
            });
        }
        for (index, subscription) in self.subscriptions.iter().enumerate() {
            if let Some(problem) = subscription.problem() {
                return Err(ManifestError::Subscription {
                    name: name.clone(),
                    hook: subscription.hook,
                    problem,
                });
            }
            if self.subscriptions[..index].iter().any(|prior| {
                prior.hook == subscription.hook
                    && Filter::overlaps(prior.filter.as_ref(), subscription.filter.as_ref())
            }) {
                return Err(ManifestError::Overlap {
                    name: name.clone(),
                    hook: subscription.hook,
                });
            }
        }
        if self.subscriptions.iter().any(Subscription::blocking)
            && self.selection.caller_can_remove()
        {
            return Err(ManifestError::Removable(name.clone()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Map, json};

    use super::*;
    use crate::verdict::{Abort, Patch};

    fn manifest(subscription: Subscription, selection: Selection) -> Manifest {
        Manifest {
            selection,
            subscriptions: vec![subscription],
            has_request_state: false,
        }
    }

    fn named() -> Selection {
        Selection::with_name("example")
    }

    #[rstest]
    #[case::abort_on_pre_call(Subscription { may_abort: true, ..Subscription::on(Hook::PreCall) })]
    #[case::read_off_path(Subscription { reads: FieldSet::of(&[Field::Usage]), ..Subscription::on_kinds(&[LifecycleKind::AttemptEnded]) })]
    #[case::awaited_reader(Subscription { awaited: true, ..Subscription::on_outcome(Hook::PostCall, CallOutcome::Success) })]
    #[case::reservation_in_place(Subscription {
        reads: FieldSet::of(&[Field::BudgetPlan, Field::BudgetReservation]),
        writes: FieldSet::of(&[Field::BudgetReservation]),
        may_abort: true,
        ..Subscription::on(Hook::PreCall)
    })]
    #[case::merge_headers(Subscription {
        writes: FieldSet::of(&[Field::ResponseHeaders]),
        ..Subscription::on(Hook::ResponseHeaders)
    })]
    fn a_declaration_the_hook_point_allows_validates(#[case] subscription: Subscription) {
        assert_eq!(manifest(subscription, named()).validate(), Ok(()));
    }

    #[rstest]
    #[case::stream(
        Subscription::on(Hook::StreamChunk),
        SubscriptionProblem::NotSubscribable
    )]
    #[case::write_elsewhere(
        Subscription { writes: FieldSet::of(&[Field::Response]), ..Subscription::on(Hook::PreCall) },
        SubscriptionProblem::Writes(FieldSet::of(&[Field::Response]))
    )]
    #[case::derived_write(
        Subscription { writes: FieldSet::of(&[Field::KeyIdentity, Field::Model]), ..Subscription::on(Hook::PreCall) },
        SubscriptionProblem::DerivedWrite(FieldSet::of(&[Field::KeyIdentity]))
    )]
    #[case::derived_write_where_nothing_is_writable(
        Subscription { writes: FieldSet::of(&[Field::Usage]), ..Subscription::on_kinds(&[LifecycleKind::AttemptEnded]) },
        SubscriptionProblem::DerivedWrite(FieldSet::of(&[Field::Usage]))
    )]
    #[case::abort_off_path(
        Subscription { may_abort: true, ..Subscription::on_kinds(&[LifecycleKind::AttemptEnded]) },
        SubscriptionProblem::NoOutcome
    )]
    #[case::awaited_abort(
        Subscription { may_abort: true, awaited: true, ..Subscription::on(Hook::PreCall) },
        SubscriptionProblem::AwaitedBlocks
    )]
    #[case::parallel_writer(
        Subscription { parallel: true, writes: FieldSet::of(&[Field::Model]), may_abort: true, ..Subscription::on(Hook::PreCall) },
        SubscriptionProblem::ParallelNotAbortOnly
    )]
    fn a_declaration_the_hook_point_rejects_names_the_problem(
        #[case] subscription: Subscription,
        #[case] problem: SubscriptionProblem,
    ) {
        let hook = subscription.hook;
        assert_eq!(
            manifest(subscription, named()).validate(),
            Err(ManifestError::Subscription {
                name: "example".into(),
                hook,
                problem
            })
        );
    }

    fn limiter() -> Subscription {
        Subscription {
            writes: FieldSet::of(&[Field::OptionalParams]),
            may_abort: true,
            ..Subscription::on(Hook::PreCall)
        }
    }

    #[rstest]
    #[case::a_declared_write(
        limiter(),
        Verdict::Patch(Patch::default().merge(Field::OptionalParams, Map::new())),
        Ok(())
    )]
    #[case::a_declared_abort(limiter(), Verdict::Abort(Abort::new(429, "slow down")), Ok(()))]
    #[case::a_write_among_declared_ones(
        limiter(),
        Verdict::Patch(
            Patch::default()
                .merge(Field::OptionalParams, Map::new())
                .set(Field::Model, json!("other"))
        ),
        Err(Violation::Writes(FieldSet::of(&[Field::Model])))
    )]
    #[case::an_abort_never_declared(
        Subscription::on(Hook::PreCall),
        Verdict::Abort(Abort::new(429, "slow down")),
        Err(Violation::Abort)
    )]
    fn a_handler_is_held_to_what_its_subscription_declared(
        #[case] subscription: Subscription,
        #[case] verdict: Verdict,
        #[case] checked: Result<(), Violation>,
    ) {
        assert_eq!(subscription.check(&verdict), checked);
    }

    #[rstest]
    #[case::no_log(Selection { honors_no_log: true, ..named() })]
    #[case::caller(Selection { opt_out_by: vec![OptOutBy::Admin, OptOutBy::Caller], ..named() })]
    fn a_blocking_callback_a_caller_could_remove_is_rejected(#[case] selection: Selection) {
        let subscription = Subscription {
            may_abort: true,
            ..Subscription::on(Hook::PreCall)
        };
        assert_eq!(
            manifest(subscription, selection).validate(),
            Err(ManifestError::Removable("example".into()))
        );
    }

    #[rstest]
    #[case::name(Selection::with_name("S3_v2"), "S3_v2")]
    #[case::alias(Selection { aliases: vec!["s3".into(), "S3".into()], ..named() }, "S3")]
    fn a_selector_that_is_not_lowercase_is_rejected(
        #[case] selection: Selection,
        #[case] selector: &str,
    ) {
        let name = selection.name.clone();
        assert_eq!(
            manifest(
                Subscription::on_kinds(&[LifecycleKind::AttemptEnded]),
                selection
            )
            .validate(),
            Err(ManifestError::NotLowercase {
                name,
                selector: selector.into()
            })
        );
    }

    fn attempt_ended() -> Subscription {
        Subscription::on_kinds(&[LifecycleKind::AttemptEnded])
    }

    fn on_outcome(outcome: CallOutcome) -> Subscription {
        Subscription::on_outcome(Hook::PostCall, outcome)
    }

    #[rstest]
    #[case::twice_unfiltered(Subscription::on(Hook::PreCall), Subscription::on(Hook::PreCall))]
    #[case::same_outcome(on_outcome(CallOutcome::Success), on_outcome(CallOutcome::Success))]
    #[case::unfiltered_and_an_outcome(
        Subscription::on(Hook::PostCall),
        on_outcome(CallOutcome::Failure)
    )]
    #[case::shared_kind(
        attempt_ended(),
        Subscription::on_kinds(&[LifecycleKind::CallEnded, LifecycleKind::AttemptEnded])
    )]
    fn overlapping_handlers_for_one_hook_are_rejected(
        #[case] first: Subscription,
        #[case] second: Subscription,
    ) {
        let hook = first.hook;
        let mut twice = manifest(first, named());
        twice.subscriptions.push(second);
        assert_eq!(
            twice.validate(),
            Err(ManifestError::Overlap {
                name: "example".into(),
                hook
            })
        );
    }

    #[rstest]
    #[case::success_and_failure(on_outcome(CallOutcome::Success), on_outcome(CallOutcome::Failure))]
    #[case::disjoint_kinds(attempt_ended(), Subscription::on_kinds(&[LifecycleKind::RouterEvent]))]
    #[case::other_hooks(
        Subscription::on(Hook::PostCall),
        Subscription::on(Hook::PostDeploymentCall)
    )]
    fn disjoint_handlers_for_one_hook_validate(
        #[case] first: Subscription,
        #[case] second: Subscription,
    ) {
        let mut both = manifest(first, named());
        both.subscriptions.push(second);
        assert_eq!(both.validate(), Ok(()));
    }

    #[rstest]
    #[case::outcome_on_pre_call(
        Subscription::filtered(Hook::PreCall, Filter::On(CallOutcome::Success)),
        SubscriptionProblem::Filter(Filter::On(CallOutcome::Success))
    )]
    #[case::kinds_on_post_call(
        Subscription::filtered(Hook::PostCall, Filter::kinds(&[LifecycleKind::AttemptEnded])),
        SubscriptionProblem::Filter(Filter::kinds(&[LifecycleKind::AttemptEnded]))
    )]
    #[case::outcome_on_lifecycle(
        Subscription::filtered(Hook::LifecycleEvent, Filter::On(CallOutcome::Failure)),
        SubscriptionProblem::Filter(Filter::On(CallOutcome::Failure))
    )]
    #[case::no_kinds(Subscription::on_kinds(&[]), SubscriptionProblem::NoKinds)]
    #[case::success_writes_the_error(
        Subscription { writes: FieldSet::of(&[Field::Error]), ..on_outcome(CallOutcome::Success) },
        SubscriptionProblem::Writes(FieldSet::of(&[Field::Error]))
    )]
    #[case::unfiltered_writes_the_response(
        Subscription { writes: FieldSet::of(&[Field::Response]), ..Subscription::on(Hook::PostCall) },
        SubscriptionProblem::Writes(FieldSet::of(&[Field::Response]))
    )]
    #[case::two_kinds_write_the_reservation(
        Subscription {
            writes: FieldSet::of(&[Field::BudgetReservation]),
            ..Subscription::on_kinds(&[LifecycleKind::AttemptEnded, LifecycleKind::CallEnded])
        },
        SubscriptionProblem::Writes(FieldSet::of(&[Field::BudgetReservation]))
    )]
    fn a_filter_the_hook_point_rejects_names_the_problem(
        #[case] subscription: Subscription,
        #[case] problem: SubscriptionProblem,
    ) {
        let hook = subscription.hook;
        assert_eq!(
            manifest(subscription, named()).validate(),
            Err(ManifestError::Subscription {
                name: "example".into(),
                hook,
                problem
            })
        );
    }

    #[rstest]
    #[case::failure_writes_the_error(Subscription {
        writes: FieldSet::of(&[Field::Error, Field::BudgetReservation]),
        may_abort: true,
        ..on_outcome(CallOutcome::Failure)
    })]
    #[case::success_writes_the_response(Subscription {
        writes: FieldSet::of(&[Field::Response]),
        may_abort: true,
        ..on_outcome(CallOutcome::Success)
    })]
    #[case::attempt_ended_writes_the_reservation(Subscription {
        writes: FieldSet::of(&[Field::BudgetReservation]),
        ..attempt_ended()
    })]
    #[case::unfiltered_aborts(Subscription { may_abort: true, ..Subscription::on(Hook::PostCall) })]
    fn a_filter_allows_what_its_events_allow(#[case] subscription: Subscription) {
        assert_eq!(manifest(subscription, named()).validate(), Ok(()));
    }

    #[rstest]
    #[case::success(
        Some(HookEvent::Outcome(CallOutcome::Success)),
        Some(CallOutcome::Success)
    )]
    #[case::failure(
        Some(HookEvent::Outcome(CallOutcome::Failure)),
        Some(CallOutcome::Failure)
    )]
    #[case::no_event(None, None)]
    fn the_subscription_for_an_event_is_the_one_whose_filter_it_passes(
        #[case] event: Option<HookEvent>,
        #[case] found: Option<CallOutcome>,
    ) {
        let mut both = manifest(on_outcome(CallOutcome::Success), named());
        both.subscriptions.push(on_outcome(CallOutcome::Failure));
        let filter = both
            .subscription(Hook::PostCall, event)
            .map(|subscription| subscription.filter.clone());
        assert_eq!(filter, found.map(|outcome| Some(Filter::On(outcome))));
    }
}
