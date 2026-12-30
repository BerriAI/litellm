//! The Python face of `litellm-policy-engine`. `litellm/rust_bridge/policy_engine.py` builds one
//! `PolicyEngine` per registry snapshot from plain tuples, reading the pydantic models with the
//! same getters the registries use. A condition pattern arrives with its compiled `re.Pattern`,
//! which Rust calls only for syntax it cannot read the way Python does. An exception raised by
//! that call is raised from the engine method that made it, as `re.fullmatch` would have.
use litellm_policy_engine::{
    Attachment, AttachmentMatches, GuardrailHooks, HostRegex, MatchContext, ModelCondition,
    PatternSpec, Pipeline, PipelineMode, Policy, PolicyEngine, PolicyVersion, Resolution,
    ResolvedPolicy,
};
use std::cell::RefCell;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type NamedPairs = Vec<(String, String)>;
type GuardrailHookRows = Vec<(String, Vec<String>)>;
type PatternRow = (String, Option<Py<PyAny>>);

thread_local! {
    static HOST_ERROR: RefCell<Option<PyErr>> = const { RefCell::new(None) };
}

fn host_regex(compiled: Py<PyAny>) -> HostRegex {
    HostRegex::new(move |value| {
        Python::attach(
            |py| match compiled.bind(py).call_method1("fullmatch", (value,)) {
                Ok(matched) => !matched.is_none(),
                Err(error) => {
                    HOST_ERROR.with(|slot| {
                        slot.borrow_mut().get_or_insert(error);
                    });
                    false
                }
            },
        )
    })
}

fn raising_host_errors<T>(run: impl FnOnce() -> T) -> PyResult<T> {
    HOST_ERROR.with(|slot| slot.borrow_mut().take());
    let value = run();
    match HOST_ERROR.with(|slot| slot.borrow_mut().take()) {
        Some(error) => Err(error),
        None => Ok(value),
    }
}

#[derive(FromPyObject)]
struct PolicyRow(
    Option<String>,
    Vec<String>,
    Vec<String>,
    Option<(Option<Vec<PatternRow>>,)>,
    Option<(String, Vec<String>)>,
);

impl TryFrom<PolicyRow> for Policy {
    type Error = PyErr;

    fn try_from(row: PolicyRow) -> PyResult<Self> {
        let PolicyRow(inherit, add, remove, condition, pipeline) = row;
        Ok(Self {
            inherit,
            add,
            remove,
            condition: condition.map(|(patterns,)| {
                patterns.map_or_else(ModelCondition::any_model, model_condition)
            }),
            pipeline: pipeline
                .map(|(mode, guardrails)| {
                    mode.parse::<PipelineMode>()
                        .map(|mode| Pipeline { mode, guardrails })
                        .map_err(|_| {
                            PyValueError::new_err("a pipeline mode is pre_call or post_call")
                        })
                })
                .transpose()?,
        })
    }
}

fn model_condition(patterns: Vec<PatternRow>) -> ModelCondition {
    ModelCondition::new(patterns.into_iter().map(|(text, compiled)| match compiled {
        Some(compiled) => PatternSpec::Regex {
            text,
            host: host_regex(compiled),
        },
        None => PatternSpec::Literal(text),
    }))
}

#[derive(FromPyObject)]
struct AttachmentRow(
    String,
    bool,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
    Option<i32>,
    bool,
);

impl From<AttachmentRow> for Attachment {
    fn from(row: AttachmentRow) -> Self {
        let AttachmentRow(policy, global, teams, keys, models, tags, priority, default) = row;
        Self {
            policy,
            global,
            teams,
            keys,
            models,
            tags,
            priority,
            default,
        }
    }
}

#[derive(FromPyObject)]
struct ContextRow(Option<String>, Option<String>, Option<String>, Vec<String>);

impl From<ContextRow> for MatchContext {
    fn from(row: ContextRow) -> Self {
        let ContextRow(team_alias, key_alias, model, tags) = row;
        Self {
            team_alias,
            key_alias,
            model,
            tags,
        }
    }
}

#[pyclass(frozen, name = "PolicyEngine")]
pub(crate) struct PyPolicyEngine {
    engine: PolicyEngine,
}

#[pymethods]
impl PyPolicyEngine {
    #[new]
    fn new(
        policies: Vec<(String, PolicyRow)>,
        versions: Vec<(String, String, PolicyRow)>,
        attachments: Vec<AttachmentRow>,
    ) -> PyResult<Self> {
        let policies: Vec<(String, Policy)> = policies
            .into_iter()
            .map(|(name, row)| Ok((name, row.try_into()?)))
            .collect::<PyResult<_>>()?;
        let versions: Vec<PolicyVersion> = versions
            .into_iter()
            .map(|(id, name, row)| {
                Ok(PolicyVersion {
                    id,
                    name,
                    policy: row.try_into()?,
                })
            })
            .collect::<PyResult<_>>()?;
        let attachments = attachments.into_iter().map(Attachment::from).collect();
        Ok(Self {
            engine: PolicyEngine::new(policies, versions, attachments),
        })
    }

    fn resolve(
        &self,
        context: ContextRow,
        guardrail_hooks: GuardrailHookRows,
        names: Vec<String>,
        version_ids: Vec<String>,
    ) -> PyResult<PolicyResolution> {
        raising_host_errors(|| {
            self.engine
                .resolve(
                    &context.into(),
                    &GuardrailHooks::new(guardrail_hooks),
                    &names,
                    &version_ids,
                )
                .into()
        })
    }

    #[pyo3(signature = (name, context=None))]
    fn policy_guardrails(
        &self,
        name: &str,
        context: Option<ContextRow>,
    ) -> PyResult<(Vec<String>, Vec<String>)> {
        let context = context.map(MatchContext::from);
        raising_host_errors(|| {
            let ResolvedPolicy {
                guardrails,
                inheritance_chain,
            } = self.engine.policy_guardrails(name, context.as_ref());
            (guardrails, inheritance_chain)
        })
    }

    fn circular_policies(&self) -> Vec<String> {
        self.engine.circular_policies()
    }

    fn attachments_in_scope(&self, context: ContextRow) -> Vec<usize> {
        self.engine.attachments_in_scope(&context.into())
    }

    fn attached_policies(
        &self,
        context: ContextRow,
        guardrail_hooks: GuardrailHookRows,
        only_applying: bool,
    ) -> PyResult<(NamedPairs, NamedPairs)> {
        raising_host_errors(|| {
            let AttachmentMatches {
                matches,
                ancestor_admissions,
            } = self.engine.attached_policies(
                &context.into(),
                &GuardrailHooks::new(guardrail_hooks),
                only_applying,
            );
            (
                matches,
                ancestor_admissions
                    .into_iter()
                    .map(|admission| (admission.policy, admission.ancestor))
                    .collect(),
            )
        })
    }
}

#[pyclass(frozen, get_all, name = "PolicyResolution")]
pub(crate) struct PolicyResolution {
    attached_policies: Vec<String>,
    unapplied_policies: Vec<String>,
    condition_misses: Vec<String>,
    policy_guardrails: Vec<(String, Vec<String>)>,
    applied_policies: Vec<String>,
    policy_sources: Vec<(String, String)>,
    guardrails: Vec<String>,
    pipelines: Vec<(String, Option<String>)>,
    pipeline_managed_guardrails: Vec<String>,
    ancestor_admissions: Vec<(String, String)>,
}

impl From<Resolution> for PolicyResolution {
    fn from(resolution: Resolution) -> Self {
        Self {
            attached_policies: resolution.attached_policies,
            unapplied_policies: resolution.unapplied_policies,
            condition_misses: resolution.condition_misses,
            policy_guardrails: resolution.policy_guardrails,
            applied_policies: resolution.applied_policies,
            policy_sources: resolution.policy_sources,
            guardrails: resolution.guardrails,
            pipelines: resolution
                .pipelines
                .into_iter()
                .map(|source| (source.policy, source.version_id))
                .collect(),
            pipeline_managed_guardrails: resolution.pipeline_managed_guardrails,
            ancestor_admissions: resolution
                .ancestor_admissions
                .into_iter()
                .map(|admission| (admission.policy, admission.ancestor))
                .collect(),
        }
    }
}
