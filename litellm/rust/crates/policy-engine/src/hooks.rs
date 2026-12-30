//! Which hooks a policy runs on. A default attachment steps aside only for a matching non-default
//! attachment that runs on one of its hooks.

use std::collections::HashMap;

use strum::{EnumString, IntoStaticStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumString, IntoStaticStr)]
pub enum PipelineMode {
    #[strum(serialize = "pre_call")]
    PreCall,
    #[strum(serialize = "post_call")]
    PostCall,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pipeline {
    pub mode: PipelineMode,
    pub guardrails: Vec<String>,
}

/// The hooks each initialized guardrail runs on, as the host reports them. Rows that share a name
/// are callbacks of one guardrail, and a guardrail without a row is not initialized.
#[derive(Debug, Clone, Default)]
pub struct GuardrailHooks(HashMap<String, Vec<String>>);

impl GuardrailHooks {
    pub fn new(callbacks: impl IntoIterator<Item = (String, Vec<String>)>) -> Self {
        let mut hooks: HashMap<String, Vec<String>> = HashMap::new();
        for (guardrail, values) in callbacks {
            hooks.entry(guardrail).or_default().extend(values);
        }
        Self(hooks)
    }

    fn runs_only_on(&self, guardrail: &str, mode: PipelineMode) -> bool {
        self.0.get(guardrail).is_some_and(|hooks| {
            !hooks.is_empty() && hooks.iter().all(|hook| hook == <&str>::from(mode))
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PolicyHooks {
    Every,
    Only(PipelineMode),
}

impl PolicyHooks {
    /// A policy runs only on its pipeline's mode when every guardrail it can run is a step of that
    /// pipeline and every step runs on that mode alone. Any other policy counts on every hook.
    pub(crate) fn of(
        pipeline: Option<&Pipeline>,
        can_run: &[&str],
        guardrail_hooks: &GuardrailHooks,
    ) -> Self {
        match pipeline {
            Some(Pipeline { mode, guardrails })
                if can_run
                    .iter()
                    .all(|guardrail| guardrails.iter().any(|step| step == guardrail))
                    && guardrails
                        .iter()
                        .all(|step| guardrail_hooks.runs_only_on(step, *mode)) =>
            {
                Self::Only(*mode)
            }
            _ => Self::Every,
        }
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::Only(own), Self::Only(theirs)) => own == theirs,
            (Self::Every, _) | (_, Self::Every) => true,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn row(guardrail: &str, hooks: &[&str]) -> (String, Vec<String>) {
        (guardrail.to_owned(), strings(hooks))
    }

    const PRE: PolicyHooks = PolicyHooks::Only(PipelineMode::PreCall);
    const POST: PolicyHooks = PolicyHooks::Only(PipelineMode::PostCall);

    #[rstest]
    #[case::one_callback_on_the_mode(vec![row("scan", &["pre_call"])], PRE)]
    #[case::every_callback_on_the_mode(vec![row("scan", &["pre_call", "pre_call"]), row("scan", &["pre_call"])], PRE)]
    #[case::also_on_another_hook(vec![row("scan", &["pre_call", "post_call"])], PolicyHooks::Every)]
    #[case::also_on_a_hook_no_pipeline_has(vec![row("scan", &["pre_call", "during_call"])], PolicyHooks::Every)]
    #[case::only_on_another_hook(vec![row("scan", &["post_call"])], PolicyHooks::Every)]
    #[case::later_callback_on_another_hook(vec![row("scan", &["pre_call"]), row("scan", &["post_call"])], PolicyHooks::Every)]
    #[case::earlier_callback_on_another_hook(vec![row("scan", &["post_call"]), row("scan", &["pre_call"])], PolicyHooks::Every)]
    #[case::callback_without_hooks(vec![row("scan", &[])], PolicyHooks::Every)]
    #[case::not_initialized(vec![row("other", &["pre_call"])], PolicyHooks::Every)]
    fn a_step_must_run_on_the_pipeline_mode_alone(
        #[case] callbacks: Vec<(String, Vec<String>)>,
        #[case] expected: PolicyHooks,
    ) {
        let pipeline = Pipeline {
            mode: PipelineMode::PreCall,
            guardrails: strings(&["scan"]),
        };
        let guardrail_hooks = GuardrailHooks::new(callbacks);
        assert_eq!(
            PolicyHooks::of(Some(&pipeline), &["scan"], &guardrail_hooks),
            expected
        );
    }

    #[rstest]
    #[case::same_mode(PRE, PRE, true)]
    #[case::other_mode(PRE, POST, false)]
    #[case::every_covers_a_mode(PolicyHooks::Every, POST, true)]
    #[case::a_mode_is_covered_by_every(PRE, PolicyHooks::Every, true)]
    #[case::every_covers_every(PolicyHooks::Every, PolicyHooks::Every, true)]
    fn overlapping_hooks(
        #[case] own: PolicyHooks,
        #[case] theirs: PolicyHooks,
        #[case] expected: bool,
    ) {
        assert_eq!(own.overlaps(theirs), expected);
    }
}
