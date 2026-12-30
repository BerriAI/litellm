//! The proxy policy engine of `litellm/proxy/policy_engine`: which policies apply to a request,
//! and the guardrails and pipelines they resolve to. Pure logic over an immutable snapshot of the
//! policy and attachment registries, so the Python proxy and the gateway can share it.

mod attachment;
mod condition;
mod hooks;

use std::collections::{HashMap, HashSet};

pub use attachment::Attachment;
pub use condition::{HostRegex, ModelCondition, PatternSpec};
use hooks::PolicyHooks;
pub use hooks::{GuardrailHooks, Pipeline, PipelineMode};

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MatchContext {
    pub team_alias: Option<String>,
    pub key_alias: Option<String>,
    pub model: Option<String>,
    pub tags: Vec<String>,
}

#[derive(Debug, Default)]
pub struct Policy {
    pub inherit: Option<String>,
    pub add: Vec<String>,
    pub remove: Vec<String>,
    pub condition: Option<ModelCondition>,
    pub pipeline: Option<Pipeline>,
}

impl Policy {
    fn applies(&self, context: &MatchContext) -> bool {
        self.condition
            .as_ref()
            .is_none_or(|condition| condition.matches(context.model.as_deref()))
    }
}

#[derive(Debug)]
pub struct PolicyVersion {
    pub id: String,
    pub name: String,
    pub policy: Policy,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineSource {
    pub policy: String,
    pub version_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AncestorAdmission {
    pub policy: String,
    pub ancestor: String,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Resolution {
    pub attached_policies: Vec<String>,
    pub unapplied_policies: Vec<String>,
    pub condition_misses: Vec<String>,
    pub policy_guardrails: Vec<(String, Vec<String>)>,
    pub applied_policies: Vec<String>,
    pub policy_sources: Vec<(String, String)>,
    pub guardrails: Vec<String>,
    pub pipelines: Vec<PipelineSource>,
    pub pipeline_managed_guardrails: Vec<String>,
    pub ancestor_admissions: Vec<AncestorAdmission>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ResolvedPolicy {
    pub guardrails: Vec<String>,
    pub inheritance_chain: Vec<String>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct AttachmentMatches {
    pub matches: Vec<(String, String)>,
    pub ancestor_admissions: Vec<AncestorAdmission>,
}

#[derive(Debug, Default)]
pub struct PolicyEngine {
    policies: HashMap<String, Policy>,
    versions: HashMap<String, (String, Policy)>,
    attachments: Vec<Attachment>,
}

struct Policies<'a> {
    engine: &'a PolicyEngine,
    overrides: HashMap<&'a str, (&'a str, &'a Policy)>,
}

impl<'a> Policies<'a> {
    fn get(&self, name: &str) -> Option<&'a Policy> {
        self.overrides
            .get(name)
            .map(|(_, policy)| *policy)
            .or_else(|| self.engine.policies.get(name))
    }

    fn version_id(&self, name: &str) -> Option<&'a str> {
        self.overrides.get(name).map(|(id, _)| *id)
    }

    fn inheritance_chain(&self, name: &'a str) -> Vec<&'a str> {
        let mut seen = HashSet::new();
        let mut chain = Vec::new();
        let mut current = Some(name);
        while let Some(name) = current {
            if !seen.insert(name) {
                break;
            }
            let Some(policy) = self.get(name) else {
                break;
            };
            chain.push(name);
            current = policy.inherit.as_deref();
        }
        chain.reverse();
        chain
    }

    fn applying_chain_members(&self, name: &'a str, context: &MatchContext) -> Vec<&'a str> {
        self.inheritance_chain(name)
            .into_iter()
            .filter(|member| {
                self.get(member)
                    .is_some_and(|policy| policy.applies(context))
            })
            .collect()
    }

    fn guardrails(&self, name: &'a str, context: Option<&MatchContext>) -> Vec<&'a str> {
        let mut guardrails = Vec::new();
        for policy in self
            .inheritance_chain(name)
            .into_iter()
            .filter_map(|member| self.get(member))
            .filter(|policy| context.is_none_or(|context| policy.applies(context)))
        {
            for guardrail in &policy.add {
                push_unique(&mut guardrails, guardrail.as_str());
            }
            guardrails.retain(|kept| !policy.remove.iter().any(|removed| removed == kept));
        }
        guardrails
    }

    /// Every guardrail the policy may run for some request. A remove behind a condition is ignored,
    /// since the condition can miss while the ancestor that added the guardrail still applies.
    fn guardrails_that_can_run(&self, name: &'a str) -> Vec<&'a str> {
        let mut guardrails: Vec<&str> = Vec::new();
        for policy in self
            .inheritance_chain(name)
            .into_iter()
            .filter_map(|member| self.get(member))
        {
            for guardrail in &policy.add {
                push_unique(&mut guardrails, guardrail.as_str());
            }
            if policy.condition.is_none() {
                guardrails.retain(|kept| !policy.remove.iter().any(|removed| removed == kept));
            }
        }
        guardrails
    }

    fn hooks(&self, name: &'a str, guardrail_hooks: &GuardrailHooks) -> PolicyHooks {
        PolicyHooks::of(
            self.get(name).and_then(|policy| policy.pipeline.as_ref()),
            &self.guardrails_that_can_run(name),
            guardrail_hooks,
        )
    }
}

fn push_unique<'a>(values: &mut Vec<&'a str>, value: &'a str) {
    if !values.contains(&value) {
        values.push(value);
    }
}

fn owned(values: Vec<&str>) -> Vec<String> {
    values.into_iter().map(str::to_owned).collect()
}

impl PolicyEngine {
    pub fn new(
        policies: impl IntoIterator<Item = (String, Policy)>,
        versions: impl IntoIterator<Item = PolicyVersion>,
        attachments: Vec<Attachment>,
    ) -> Self {
        Self {
            policies: policies.into_iter().collect(),
            versions: versions
                .into_iter()
                .map(|version| (version.id, (version.name, version.policy)))
                .collect(),
            attachments,
        }
    }

    fn attached<'a>(
        &'a self,
        context: &MatchContext,
        policies: &Policies<'a>,
        guardrail_hooks: &GuardrailHooks,
        only_applying: bool,
        admissions: &mut Vec<AncestorAdmission>,
    ) -> Vec<&'a Attachment> {
        let mut in_scope = Vec::new();
        for attachment in &self.attachments {
            if !attachment.in_scope(context) {
                continue;
            }
            if !only_applying {
                in_scope.push(attachment);
                continue;
            }
            let applying = policies.applying_chain_members(&attachment.policy, context);
            let Some(first) = applying.first() else {
                continue;
            };
            if !applying.contains(&attachment.policy.as_str()) {
                admissions.push(AncestorAdmission {
                    policy: attachment.policy.clone(),
                    ancestor: (*first).to_owned(),
                });
            }
            in_scope.push(attachment);
        }
        let claimed: Vec<PolicyHooks> = in_scope
            .iter()
            .filter(|attachment| !attachment.default)
            .map(|attachment| policies.hooks(&attachment.policy, guardrail_hooks))
            .collect();
        in_scope.retain(|attachment| {
            if !attachment.default || claimed.is_empty() {
                return true;
            }
            let own = policies.hooks(&attachment.policy, guardrail_hooks);
            !claimed.iter().any(|claim| claim.overlaps(own))
        });
        in_scope.sort_by_key(|attachment| attachment.order());
        let mut seen = HashSet::new();
        in_scope.retain(|attachment| seen.insert(attachment.policy.as_str()));
        in_scope
    }

    fn base(&self) -> Policies<'_> {
        Policies {
            engine: self,
            overrides: HashMap::new(),
        }
    }

    /// Registry policies whose inheritance chain loops back on itself, sorted by name
    pub fn circular_policies(&self) -> Vec<String> {
        let mut circular: Vec<String> = self
            .policies
            .keys()
            .filter(|name| self.inherits_in_a_loop(name))
            .cloned()
            .collect();
        circular.sort_unstable();
        circular
    }

    fn inherits_in_a_loop(&self, name: &str) -> bool {
        let mut seen = HashSet::new();
        let mut current = Some(name);
        while let Some(name) = current {
            if !seen.insert(name) {
                return true;
            }
            current = self
                .policies
                .get(name)
                .and_then(|policy| policy.inherit.as_deref());
        }
        false
    }

    pub fn policy_guardrails(&self, name: &str, context: Option<&MatchContext>) -> ResolvedPolicy {
        let base = self.base();
        ResolvedPolicy {
            guardrails: owned(base.guardrails(name, context)),
            inheritance_chain: owned(base.inheritance_chain(name)),
        }
    }

    /// The policies attached to the context. A default attachment is dropped only when a matching
    /// non-default attachment runs on one of its hooks.
    pub fn attached_policies(
        &self,
        context: &MatchContext,
        guardrail_hooks: &GuardrailHooks,
        only_applying: bool,
    ) -> AttachmentMatches {
        let base = self.base();
        let mut ancestor_admissions = Vec::new();
        let matches = self
            .attached(
                context,
                &base,
                guardrail_hooks,
                only_applying,
                &mut ancestor_admissions,
            )
            .into_iter()
            .map(|attachment| (attachment.policy.clone(), attachment.match_reason(context)))
            .collect();
        AttachmentMatches {
            matches,
            ancestor_admissions,
        }
    }

    /// Positions of the attachments whose scope admits the context, whether or not their policy applies
    pub fn attachments_in_scope(&self, context: &MatchContext) -> Vec<usize> {
        self.attachments
            .iter()
            .enumerate()
            .filter(|(_, attachment)| attachment.in_scope(context))
            .map(|(position, _)| position)
            .collect()
    }

    pub fn resolve(
        &self,
        context: &MatchContext,
        guardrail_hooks: &GuardrailHooks,
        names: &[String],
        version_ids: &[String],
    ) -> Resolution {
        let mut overrides = HashMap::new();
        let mut fetched = Vec::new();
        for id in version_ids {
            if let Some((name, policy)) = self.versions.get(id) {
                overrides.insert(name.as_str(), (id.as_str(), policy));
                fetched.push(name.as_str());
            }
        }
        let merged = Policies {
            engine: self,
            overrides,
        };
        let mut ancestor_admissions = Vec::new();
        let attached = self.attached(
            context,
            &merged,
            guardrail_hooks,
            true,
            &mut ancestor_admissions,
        );

        let mut candidates = Vec::new();
        for name in attached
            .iter()
            .map(|attachment| attachment.policy.as_str())
            .chain(names.iter().map(String::as_str))
            .chain(fetched)
        {
            push_unique(&mut candidates, name);
        }
        let (applied, unapplied): (Vec<&str>, Vec<&str>) = candidates
            .into_iter()
            .partition(|name| !merged.applying_chain_members(name, context).is_empty());
        let mut condition_misses = Vec::new();
        for member in applied
            .iter()
            .flat_map(|name| merged.inheritance_chain(name))
            .filter(|member| {
                merged
                    .get(member)
                    .is_some_and(|policy| !policy.applies(context))
            })
        {
            push_unique(&mut condition_misses, member);
        }
        let policy_sources = applied
            .iter()
            .filter_map(|name| {
                attached
                    .iter()
                    .find(|attachment| attachment.policy == *name)
                    .map(|attachment| ((*name).to_owned(), attachment.match_reason(context)))
            })
            .collect();

        let contributions: Vec<(&str, Vec<&str>)> = applied
            .iter()
            .map(|name| (*name, merged.guardrails(name, Some(context))))
            .collect();
        let mut guardrails = Vec::new();
        for guardrail in contributions.iter().flat_map(|(_, added)| added.iter()) {
            push_unique(&mut guardrails, guardrail);
        }

        let pipelines: Vec<(&str, &Vec<String>)> = applied
            .iter()
            .filter_map(|name| {
                let policy = merged.get(name).filter(|policy| policy.applies(context))?;
                policy
                    .pipeline
                    .as_ref()
                    .map(|pipeline| (*name, &pipeline.guardrails))
            })
            .collect();
        let mut pipeline_managed_guardrails = Vec::new();
        for guardrail in pipelines.iter().flat_map(|(_, steps)| steps.iter()) {
            push_unique(&mut pipeline_managed_guardrails, guardrail.as_str());
        }

        Resolution {
            attached_policies: attached
                .iter()
                .map(|attachment| attachment.policy.clone())
                .collect(),
            unapplied_policies: owned(unapplied),
            condition_misses: owned(condition_misses),
            policy_guardrails: contributions
                .into_iter()
                .map(|(name, added)| (name.to_owned(), owned(added)))
                .collect(),
            applied_policies: owned(applied),
            policy_sources,
            guardrails: owned(guardrails),
            pipelines: pipelines
                .into_iter()
                .map(|(name, _)| PipelineSource {
                    policy: name.to_owned(),
                    version_id: merged.version_id(name).map(str::to_owned),
                })
                .collect(),
            pipeline_managed_guardrails: owned(pipeline_managed_guardrails),
            ancestor_admissions,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn policy(inherit: Option<&str>, add: &[&str], remove: &[&str]) -> Policy {
        Policy {
            inherit: inherit.map(str::to_owned),
            add: strings(add),
            remove: strings(remove),
            ..Policy::default()
        }
    }

    fn only_for(model: &str, policy: Policy) -> Policy {
        Policy {
            condition: Some(ModelCondition::new([PatternSpec::Regex {
                text: model.to_owned(),
                host: HostRegex::new(|_| unreachable!()),
            }])),
            ..policy
        }
    }

    fn global(policy: &str) -> Attachment {
        Attachment {
            policy: policy.to_owned(),
            global: true,
            ..Attachment::default()
        }
    }

    fn context(model: &str) -> MatchContext {
        MatchContext {
            model: Some(model.to_owned()),
            ..MatchContext::default()
        }
    }

    #[fixture]
    fn engine() -> PolicyEngine {
        PolicyEngine::new(
            [
                ("base".to_owned(), policy(None, &["pii", "toxicity"], &[])),
                (
                    "child".to_owned(),
                    only_for("gpt-.*", policy(Some("base"), &["audit"], &["toxicity"])),
                ),
                ("loop-a".to_owned(), policy(Some("loop-b"), &["a"], &[])),
                ("loop-b".to_owned(), policy(Some("loop-a"), &["b"], &[])),
                ("orphan".to_owned(), policy(Some("missing"), &["o"], &[])),
                (
                    "piped".to_owned(),
                    Policy {
                        pipeline: Some(Pipeline {
                            mode: PipelineMode::PreCall,
                            guardrails: strings(&["pii", "judge", "pii"]),
                        }),
                        ..policy(None, &["judge"], &[])
                    },
                ),
            ],
            [PolicyVersion {
                id: "v1".to_owned(),
                name: "base".to_owned(),
                policy: only_for("claude-.*", policy(None, &["draft"], &[])),
            }],
            vec![global("child")],
        )
    }

    #[rstest]
    fn resolution_explains_what_was_attached_skipped_and_contributed(engine: PolicyEngine) {
        let resolution = engine.resolve(
            &context("claude-3"),
            &GuardrailHooks::default(),
            &strings(&["missing", "orphan"]),
            &[],
        );
        assert_eq!(resolution.attached_policies, strings(&["child"]));
        assert_eq!(resolution.applied_policies, strings(&["child", "orphan"]));
        assert_eq!(resolution.unapplied_policies, strings(&["missing"]));
        assert_eq!(resolution.condition_misses, strings(&["child"]));
        assert_eq!(
            resolution.policy_guardrails,
            vec![
                ("child".to_owned(), strings(&["pii", "toxicity"])),
                ("orphan".to_owned(), strings(&["o"])),
            ]
        );
    }

    #[rstest]
    fn child_condition_hit_adds_and_removes_through_the_chain(engine: PolicyEngine) {
        let resolution = engine.resolve(&context("gpt-4"), &GuardrailHooks::default(), &[], &[]);
        assert_eq!(resolution.applied_policies, strings(&["child"]));
        assert_eq!(
            resolution.policy_sources,
            vec![("child".to_owned(), "scope:*".to_owned())]
        );
        assert_eq!(resolution.guardrails, strings(&["pii", "audit"]));
        assert!(resolution.ancestor_admissions.is_empty());
    }

    #[rstest]
    fn child_condition_miss_still_applies_through_its_ancestor(engine: PolicyEngine) {
        let resolution = engine.resolve(&context("claude-3"), &GuardrailHooks::default(), &[], &[]);
        assert_eq!(resolution.applied_policies, strings(&["child"]));
        assert_eq!(resolution.guardrails, strings(&["pii", "toxicity"]));
        assert_eq!(
            resolution.ancestor_admissions,
            vec![AncestorAdmission {
                policy: "child".to_owned(),
                ancestor: "base".to_owned(),
            }]
        );
    }

    #[rstest]
    #[case::cycle_keeps_the_walk_up_to_the_repeat(&["loop-a"], &["b", "a"])]
    #[case::missing_parent_ends_the_chain(&["orphan"], &["o"])]
    #[case::unknown_request_policy_is_dropped(&["nope"], &[])]
    fn inheritance_edges(#[case] names: &[&str], #[case] expected_guardrails: &[&str]) {
        let engine = PolicyEngine::new(engine().policies.into_iter(), [], Vec::new());
        let resolution = engine.resolve(
            &context("m"),
            &GuardrailHooks::default(),
            &strings(names),
            &[],
        );
        assert_eq!(resolution.guardrails, strings(expected_guardrails));
        assert!(resolution.policy_sources.is_empty());
    }

    #[rstest]
    fn version_override_replaces_the_named_policy_for_this_request(engine: PolicyEngine) {
        let resolution = engine.resolve(
            &context("claude-3"),
            &GuardrailHooks::default(),
            &[],
            &strings(&["v1", "unknown"]),
        );
        assert_eq!(resolution.applied_policies, strings(&["child", "base"]));
        assert_eq!(resolution.guardrails, strings(&["draft"]));
    }

    #[rstest]
    fn a_version_whose_condition_misses_switches_its_policy_off() {
        let engine = PolicyEngine::new(
            [("base".to_owned(), policy(None, &["base-guard"], &[]))],
            [PolicyVersion {
                id: "v1".to_owned(),
                name: "base".to_owned(),
                policy: only_for("claude-.*", policy(None, &["draft"], &[])),
            }],
            vec![global("base")],
        );
        let with_version = engine.resolve(
            &context("gpt-4"),
            &GuardrailHooks::default(),
            &[],
            &strings(&["v1"]),
        );
        assert_eq!(with_version.applied_policies, Vec::<String>::new());
        assert_eq!(with_version.guardrails, Vec::<String>::new());
        assert_eq!(with_version.unapplied_policies, strings(&["base"]));
        let without_version =
            engine.resolve(&context("gpt-4"), &GuardrailHooks::default(), &[], &[]);
        assert_eq!(without_version.guardrails, strings(&["base-guard"]));
    }

    #[rstest]
    fn pipelines_record_their_policy_and_managed_guardrails(engine: PolicyEngine) {
        let resolution = engine.resolve(
            &context("m"),
            &GuardrailHooks::default(),
            &strings(&["piped"]),
            &[],
        );
        assert_eq!(
            resolution.pipelines,
            vec![PipelineSource {
                policy: "piped".to_owned(),
                version_id: None,
            }]
        );
        assert_eq!(
            resolution.pipeline_managed_guardrails,
            strings(&["pii", "judge"])
        );
    }

    #[rstest]
    fn a_default_yields_to_a_matching_policy_without_a_pipeline() {
        let engine = PolicyEngine::new(
            [
                ("fallback".to_owned(), policy(None, &["f"], &[])),
                ("team".to_owned(), policy(None, &["t"], &[])),
            ],
            [],
            vec![
                Attachment {
                    default: true,
                    ..global("fallback")
                },
                Attachment {
                    policy: "team".to_owned(),
                    teams: strings(&["a"]),
                    ..Attachment::default()
                },
            ],
        );
        let in_team = MatchContext {
            team_alias: Some("a".to_owned()),
            ..MatchContext::default()
        };
        assert_eq!(
            engine
                .resolve(&in_team, &GuardrailHooks::default(), &[], &[])
                .applied_policies,
            strings(&["team"])
        );
        let elsewhere = engine.resolve(
            &MatchContext::default(),
            &GuardrailHooks::default(),
            &[],
            &[],
        );
        assert_eq!(elsewhere.applied_policies, strings(&["fallback"]));
        assert_eq!(
            elsewhere.policy_sources,
            vec![("fallback".to_owned(), "default:scope:*".to_owned())]
        );
    }

    fn piped(mode: PipelineMode, steps: &[&str], policy: Policy) -> Policy {
        Policy {
            pipeline: Some(Pipeline {
                mode,
                guardrails: strings(steps),
            }),
            ..policy
        }
    }

    fn conditional(condition: ModelCondition, policy: Policy) -> Policy {
        Policy {
            condition: Some(condition),
            ..policy
        }
    }

    #[fixture]
    fn one_hook_each() -> GuardrailHooks {
        GuardrailHooks::new([
            ("input-scan".to_owned(), strings(&["pre_call"])),
            ("output-scan".to_owned(), strings(&["post_call"])),
        ])
    }

    fn default_output_and_override(
        override_policy: Option<Policy>,
        versions: Vec<PolicyVersion>,
    ) -> PolicyEngine {
        let output = policy(None, &["output-scan"], &[]);
        PolicyEngine::new(
            [
                (
                    "output".to_owned(),
                    piped(PipelineMode::PostCall, &["output-scan"], output),
                ),
                (
                    "base".to_owned(),
                    policy(None, &["input-scan", "output-scan"], &[]),
                ),
            ]
            .into_iter()
            .chain(override_policy.map(|policy| ("override".to_owned(), policy))),
            versions,
            vec![
                Attachment {
                    default: true,
                    ..global("output")
                },
                global("override"),
            ],
        )
    }

    fn attached_names(
        engine: &PolicyEngine,
        guardrail_hooks: &GuardrailHooks,
        only_applying: bool,
    ) -> Vec<String> {
        engine
            .attached_policies(&context("m"), guardrail_hooks, only_applying)
            .matches
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }

    #[rstest]
    #[case::pipeline_on_another_hook(
        piped(PipelineMode::PreCall, &["input-scan"], policy(None, &["input-scan"], &[])),
        &["output", "override"]
    )]
    #[case::pipeline_steps_that_add_nothing(
        piped(PipelineMode::PreCall, &["input-scan"], Policy::default()),
        &["output", "override"]
    )]
    #[case::pipeline_on_the_same_hook(
        piped(PipelineMode::PostCall, &["output-scan"], policy(None, &["output-scan"], &[])),
        &["override"]
    )]
    #[case::no_pipeline(policy(None, &["input-scan"], &[]), &["override"])]
    #[case::adds_a_guardrail_outside_its_pipeline(
        piped(PipelineMode::PreCall, &["input-scan"], policy(None, &["input-scan", "output-scan"], &[])),
        &["override"]
    )]
    #[case::inherits_a_guardrail_outside_its_pipeline(
        piped(PipelineMode::PreCall, &["input-scan"], policy(Some("base"), &[], &[])),
        &["override"]
    )]
    #[case::removes_the_inherited_guardrail(
        piped(PipelineMode::PreCall, &["input-scan"], policy(Some("base"), &[], &["output-scan"])),
        &["output", "override"]
    )]
    #[case::removes_the_inherited_guardrail_behind_a_condition(
        conditional(
            ModelCondition::new([PatternSpec::Literal("m".to_owned())]),
            piped(PipelineMode::PreCall, &["input-scan"], policy(Some("base"), &[], &["output-scan"])),
        ),
        &["override"]
    )]
    #[case::removes_the_inherited_guardrail_behind_a_condition_without_a_model(
        conditional(
            ModelCondition::any_model(),
            piped(PipelineMode::PreCall, &["input-scan"], policy(Some("base"), &[], &["output-scan"])),
        ),
        &["override"]
    )]
    fn a_default_yields_only_to_an_override_on_one_of_its_hooks(
        one_hook_each: GuardrailHooks,
        #[case] override_policy: Policy,
        #[case] expected: &[&str],
    ) {
        let engine = default_output_and_override(Some(override_policy), Vec::new());
        assert_eq!(
            attached_names(&engine, &one_hook_each, true),
            strings(expected)
        );
        assert_eq!(
            engine
                .resolve(&context("m"), &one_hook_each, &[], &[])
                .applied_policies,
            strings(expected)
        );
    }

    #[rstest]
    #[case::ignored_when_only_applying_policies_count(true, &["output"])]
    #[case::claims_every_hook_otherwise(false, &["override"])]
    fn an_override_missing_from_the_registry(
        one_hook_each: GuardrailHooks,
        #[case] only_applying: bool,
        #[case] expected: &[&str],
    ) {
        let engine = default_output_and_override(None, Vec::new());
        assert_eq!(
            attached_names(&engine, &one_hook_each, only_applying),
            strings(expected)
        );
    }

    #[rstest]
    fn a_version_override_claims_its_own_hooks(one_hook_each: GuardrailHooks) {
        let registered = policy(None, &["input-scan"], &[]);
        let version = PolicyVersion {
            id: "v1".to_owned(),
            name: "override".to_owned(),
            policy: piped(
                PipelineMode::PreCall,
                &["input-scan"],
                policy(None, &["input-scan"], &[]),
            ),
        };
        let engine = default_output_and_override(Some(registered), vec![version]);
        let applied = |version_ids: &[String]| {
            engine
                .resolve(&context("m"), &one_hook_each, &[], version_ids)
                .applied_policies
        };
        assert_eq!(applied(&[]), strings(&["override"]));
        assert_eq!(applied(&strings(&["v1"])), strings(&["output", "override"]));
    }

    #[rstest]
    #[case::without_context_every_chain_member_counts(None, &["pii", "audit"])]
    #[case::with_context_conditions_filter_the_chain(Some("claude-3"), &["pii", "toxicity"])]
    fn one_policy_resolves_through_its_chain(
        engine: PolicyEngine,
        #[case] model: Option<&str>,
        #[case] guardrails: &[&str],
    ) {
        let context = model.map(context);
        let resolved = engine.policy_guardrails("child", context.as_ref());
        assert_eq!(resolved.guardrails, strings(guardrails));
        assert_eq!(resolved.inheritance_chain, strings(&["base", "child"]));
    }

    #[rstest]
    fn unknown_policy_resolves_to_nothing(engine: PolicyEngine) {
        assert_eq!(
            engine.policy_guardrails("nope", None),
            ResolvedPolicy::default()
        );
    }

    #[rstest]
    #[case::every_in_scope_attachment(false, &["ghost", "base"])]
    #[case::only_policies_that_apply(true, &["base"])]
    fn attachment_matching(#[case] only_applying: bool, #[case] expected: &[&str]) {
        let engine = PolicyEngine::new(
            [("base".to_owned(), policy(None, &["pii"], &[]))],
            [],
            vec![global("ghost"), global("base")],
        );
        let matched =
            engine.attached_policies(&context("m"), &GuardrailHooks::default(), only_applying);
        let names: Vec<&str> = matched
            .matches
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, expected);
    }

    #[test]
    fn attachments_in_scope_ignores_defaults_and_whether_the_policy_applies() {
        let engine = PolicyEngine::new(
            [],
            [],
            vec![
                global("ghost"),
                Attachment {
                    policy: "team".to_owned(),
                    teams: strings(&["a*"]),
                    ..Attachment::default()
                },
                Attachment {
                    default: true,
                    ..global("fallback")
                },
            ],
        );
        assert_eq!(engine.attachments_in_scope(&context("m")), [0, 2]);
        let in_team = MatchContext {
            team_alias: Some("ab".to_owned()),
            ..MatchContext::default()
        };
        assert_eq!(engine.attachments_in_scope(&in_team), [0, 1, 2]);
    }

    #[test]
    fn circular_policies_names_every_policy_whose_chain_loops() {
        let engine = PolicyEngine::new(
            [
                ("a".to_owned(), policy(Some("b"), &[], &[])),
                ("b".to_owned(), policy(Some("a"), &[], &[])),
                ("into-loop".to_owned(), policy(Some("a"), &[], &[])),
                ("self".to_owned(), policy(Some("self"), &[], &[])),
                ("plain".to_owned(), policy(Some("missing"), &[], &[])),
            ],
            [],
            Vec::new(),
        );
        assert_eq!(
            engine.circular_policies(),
            strings(&["a", "b", "into-loop", "self"])
        );
    }
}
