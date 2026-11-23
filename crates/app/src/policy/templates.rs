//! The helpers around the built-in policy templates (design §8.23.2): listing and lookup, the
//! enrichment of a template with names a model discovers, the suggestion of templates for what a
//! user wants to block, and the test of a template's guardrails. A call to a model goes through
//! [`AssistModel`], whose production implementation runs it as a subcall of the caller's team, so
//! it is admitted and billed like any call. A model's answer is data: names are cleaned and capped,
//! ids it invented are dropped, and a refused or failed call is reported in `warnings`, never as an
//! empty success.

use std::collections::BTreeMap;

use futures_util::future::BoxFuture;
use litellm_domain::authz::{Action, AdminResource, Decision, RoleScope, Target, authorize};
use litellm_domain::ids::OrgId;
use litellm_domain::platform::policy::templates::{
    DEFAULT_ASSIST_MODEL, ENRICH_TEMPERATURE, MAX_COMPETITOR_NAMES, NO_MATCH_EXPLANATION,
    SUGGEST_TEMPERATURE, SUGGEST_TOOL_NAME, Suggestion, TESTABLE_GUARDRAIL, Template, TestAction,
    builtin, clean_name, discovery_prompt, enrich_definitions, find, guardrail_type,
    overall_action, parse_names, parse_variations, read_suggestion, refinement_prompt,
    suggest_system_prompt, suggest_tool_parameters, suggest_user_prompt, variations_prompt,
};
use litellm_ports::tenancy::Actor;
use serde_json::{Map, Value};

/// A tool a model is forced to call.
#[derive(Debug, Clone, PartialEq)]
pub struct AssistTool {
    pub name: &'static str,
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssistRequest {
    pub model: String,
    pub system: Option<String>,
    pub user: String,
    pub temperature: f64,
    pub tool: Option<AssistTool>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AssistReply {
    pub text: String,
    /// The arguments of the forced tool call, when the model made one.
    pub tool_arguments: Option<String>,
}

/// Why a model call gave no answer. A budget denial is told apart from the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum AssistFailure {
    #[error("the call was not admitted")]
    BudgetDenied,
    #[error("the model does not support tool calling")]
    ToolsUnsupported,
    #[error("the call failed")]
    Failed,
}

impl AssistFailure {
    fn warning(self, what: &str) -> String {
        match self {
            AssistFailure::BudgetDenied => format!("{what} was not run: budget_denied"),
            AssistFailure::ToolsUnsupported => format!("{what} was not run: tools_unsupported"),
            AssistFailure::Failed => format!("{what} failed"),
        }
    }
}

/// Runs a call to a model on behalf of `actor`: as a subcall of the actor's team, with the origin
/// `policy_template_assist`.
pub trait AssistModel: Send + Sync {
    fn ask<'a>(
        &'a self,
        actor: &'a Actor,
        request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>>;
}

/// The result of running one guardrail definition of a template against a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestEntry {
    pub guardrail: String,
    pub action: TestAction,
    pub output: String,
    pub details: String,
}

/// Runs one `litellm_content_filter` definition against `text`.
pub trait DefinitionTester: Send + Sync {
    fn run<'a>(&'a self, definition: &'a Value, text: &'a str) -> BoxFuture<'a, TestEntry>;
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TemplateError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("{0}")]
    Invalid(&'static str),
    #[error("the template does not support enrichment")]
    NoEnrichment,
    #[error("the model does not support tool calling")]
    ToolsUnsupported,
    #[error("the call was not admitted")]
    BudgetDenied,
    #[error("the service is unavailable")]
    Unavailable,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EnrichRequest {
    pub template_id: String,
    pub parameters: Map<String, Value>,
    pub model: Option<String>,
    pub competitors: Option<Vec<String>>,
    pub instruction: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Enriched {
    pub definitions: Vec<Value>,
    pub competitors: Vec<String>,
    pub variations: BTreeMap<String, Vec<String>>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SuggestRequest {
    pub examples: Vec<String>,
    pub description: String,
    pub model: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TemplateTest {
    pub overall: TestAction,
    pub results: Vec<TestEntry>,
}

pub struct PolicyTemplates<M, T> {
    model: M,
    tester: T,
}

fn actor_orgs(actor: &Actor) -> Vec<OrgId> {
    actor
        .subject
        .grants
        .iter()
        .filter_map(|grant| match grant.scope {
            RoleScope::Org(org) => Some(org),
            RoleScope::Platform | RoleScope::Team(_) | RoleScope::Project(_) => None,
        })
        .collect()
}

/// Whoever may dry-run a policy (`policy:test`) may use the template helpers: a platform admin,
/// or an org admin of some organization.
fn may_assist(actor: &Actor) -> bool {
    let allowed = |org: Option<OrgId>| {
        let target = Target {
            org,
            ..Target::default()
        };
        matches!(
            authorize(
                &actor.subject,
                &Action::Test(AdminResource::Policies),
                &target
            ),
            Decision::Allow
        )
    };
    allowed(None) || actor_orgs(actor).into_iter().any(|org| allowed(Some(org)))
}

fn failure_error(failure: AssistFailure) -> TemplateError {
    match failure {
        AssistFailure::BudgetDenied => TemplateError::BudgetDenied,
        AssistFailure::ToolsUnsupported => TemplateError::ToolsUnsupported,
        AssistFailure::Failed => TemplateError::Unavailable,
    }
}

impl<M: AssistModel, T: DefinitionTester> PolicyTemplates<M, T> {
    pub fn new(model: M, tester: T) -> PolicyTemplates<M, T> {
        PolicyTemplates { model, tester }
    }

    /// The built-in templates, the one source of both the list and the lookups.
    pub fn list(&self, actor: &Actor) -> Result<&'static [Template], TemplateError> {
        if !may_assist(actor) {
            return Err(TemplateError::Forbidden);
        }
        Ok(builtin())
    }

    pub fn get(&self, actor: &Actor, id: &str) -> Result<&'static Template, TemplateError> {
        find(self.list(actor)?, id).ok_or(TemplateError::NotFound)
    }

    async fn names(
        &self,
        actor: &Actor,
        model: &str,
        prompt: String,
        warnings: &mut Vec<String>,
    ) -> Vec<String> {
        let asked = self
            .model
            .ask(
                actor,
                AssistRequest {
                    model: model.to_owned(),
                    system: None,
                    user: prompt,
                    temperature: ENRICH_TEMPERATURE,
                    tool: None,
                },
            )
            .await;
        match asked {
            Ok(reply) => parse_names(&reply.text),
            Err(failure) => {
                warnings.push(failure.warning("the discovery of competitors"));
                Vec::new()
            }
        }
    }

    /// Fills the template's guardrail definitions with the competitor names of the brand, from the
    /// request's own list, from a refinement of it, or from a discovery by the model.
    pub async fn enrich(
        &self,
        actor: &Actor,
        request: EnrichRequest,
    ) -> Result<Enriched, TemplateError> {
        let template = self.get(actor, &request.template_id)?;
        let enrichment = template
            .llm_enrichment
            .as_ref()
            .ok_or(TemplateError::NoEnrichment)?;
        if request
            .competitors
            .as_ref()
            .is_some_and(|names| names.len() > MAX_COMPETITOR_NAMES)
        {
            return Err(TemplateError::Invalid("too many competitors are listed"));
        }
        let brand = request
            .parameters
            .get(&enrichment.parameter)
            .and_then(Value::as_str)
            .filter(|brand| !brand.trim().is_empty())
            .ok_or(TemplateError::Invalid("the brand parameter is required"))?;
        let model = request.model.as_deref().unwrap_or(DEFAULT_ASSIST_MODEL);
        let mut warnings = Vec::new();
        let given: Vec<String> = request
            .competitors
            .iter()
            .flatten()
            .filter_map(|name| clean_name(name))
            .collect();
        let competitors = match (&request.instruction, given.is_empty()) {
            (Some(instruction), false) => {
                let prompt = refinement_prompt(instruction, &given, brand);
                let added = self.names(actor, model, prompt, &mut warnings).await;
                let lower: Vec<String> = given.iter().map(|name| name.to_lowercase()).collect();
                let mut all = given;
                all.extend(
                    added
                        .into_iter()
                        .filter(|name| !lower.contains(&name.to_lowercase())),
                );
                all.truncate(MAX_COMPETITOR_NAMES);
                all
            }
            (None, false) => given,
            (_, true) => {
                let prompt = discovery_prompt(enrichment, brand);
                self.names(actor, model, prompt, &mut warnings).await
            }
        };
        let variations = self
            .variations(actor, model, &competitors, &mut warnings)
            .await;
        Ok(Enriched {
            definitions: enrich_definitions(
                &template.guardrail_definitions,
                &competitors,
                brand,
                &variations,
            ),
            competitors,
            variations,
            warnings,
        })
    }

    async fn variations(
        &self,
        actor: &Actor,
        model: &str,
        names: &[String],
        warnings: &mut Vec<String>,
    ) -> BTreeMap<String, Vec<String>> {
        if names.is_empty() {
            return BTreeMap::new();
        }
        let asked = self
            .model
            .ask(
                actor,
                AssistRequest {
                    model: model.to_owned(),
                    system: None,
                    user: variations_prompt(names),
                    temperature: ENRICH_TEMPERATURE,
                    tool: None,
                },
            )
            .await;
        match asked {
            Ok(reply) => parse_variations(&reply.text, names),
            Err(failure) => {
                warnings.push(failure.warning("the generation of alternate spellings"));
                BTreeMap::new()
            }
        }
    }

    /// The templates a model selects for what the user wants to block. A model that cannot call a
    /// tool is refused, and a refused or failed call is an error.
    pub async fn suggest(
        &self,
        actor: &Actor,
        request: SuggestRequest,
    ) -> Result<Suggestion, TemplateError> {
        let templates = self.list(actor)?;
        let asked = self
            .model
            .ask(
                actor,
                AssistRequest {
                    model: request
                        .model
                        .unwrap_or_else(|| DEFAULT_ASSIST_MODEL.to_owned()),
                    system: Some(suggest_system_prompt(templates)),
                    user: suggest_user_prompt(&request.examples, &request.description),
                    temperature: SUGGEST_TEMPERATURE,
                    tool: Some(AssistTool {
                        name: SUGGEST_TOOL_NAME,
                        parameters: suggest_tool_parameters(),
                    }),
                },
            )
            .await
            .map_err(failure_error)?;
        Ok(match asked.tool_arguments {
            Some(arguments) => read_suggestion(&arguments, templates),
            None => Suggestion {
                selected_templates: Vec::new(),
                explanation: NO_MATCH_EXPLANATION.to_owned(),
            },
        })
    }

    /// Runs the definitions against `text`: a guardrail of another type than a content filter is
    /// `unsupported` and never run. The overall action is the worst one.
    pub async fn test(
        &self,
        actor: &Actor,
        definitions: &[Value],
        text: &str,
    ) -> Result<TemplateTest, TemplateError> {
        if !may_assist(actor) {
            return Err(TemplateError::Forbidden);
        }
        let mut results = Vec::with_capacity(definitions.len());
        for definition in definitions {
            let kind = guardrail_type(definition);
            if kind == TESTABLE_GUARDRAIL {
                results.push(self.tester.run(definition, text).await);
            } else {
                results.push(TestEntry {
                    guardrail: definition
                        .get("guardrail_name")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_owned(),
                    action: TestAction::Unsupported,
                    output: text.to_owned(),
                    details: format!("Preview not available for guardrail type: {kind}"),
                });
            }
        }
        Ok(TemplateTest {
            overall: overall_action(results.iter().map(|entry| entry.action)),
            results,
        })
    }
}

/// What the HTTP edge of the template helpers calls, behind one trait so that a route group holds
/// one service type.
pub trait PolicyTemplateFlows: Send + Sync + 'static {
    fn list(&self, actor: &Actor) -> Result<&'static [Template], TemplateError>;

    fn get(&self, actor: &Actor, id: &str) -> Result<&'static Template, TemplateError>;

    fn enrich(
        &self,
        actor: &Actor,
        request: EnrichRequest,
    ) -> impl std::future::Future<Output = Result<Enriched, TemplateError>> + Send;

    fn suggest(
        &self,
        actor: &Actor,
        request: SuggestRequest,
    ) -> impl std::future::Future<Output = Result<Suggestion, TemplateError>> + Send;

    fn test(
        &self,
        actor: &Actor,
        definitions: &[Value],
        text: &str,
    ) -> impl std::future::Future<Output = Result<TemplateTest, TemplateError>> + Send;
}

impl<M, T> PolicyTemplateFlows for PolicyTemplates<M, T>
where
    M: AssistModel + 'static,
    T: DefinitionTester + 'static,
{
    fn list(&self, actor: &Actor) -> Result<&'static [Template], TemplateError> {
        PolicyTemplates::list(self, actor)
    }

    fn get(&self, actor: &Actor, id: &str) -> Result<&'static Template, TemplateError> {
        PolicyTemplates::get(self, actor, id)
    }

    async fn enrich(
        &self,
        actor: &Actor,
        request: EnrichRequest,
    ) -> Result<Enriched, TemplateError> {
        PolicyTemplates::enrich(self, actor, request).await
    }

    async fn suggest(
        &self,
        actor: &Actor,
        request: SuggestRequest,
    ) -> Result<Suggestion, TemplateError> {
        PolicyTemplates::suggest(self, actor, request).await
    }

    async fn test(
        &self,
        actor: &Actor,
        definitions: &[Value],
        text: &str,
    ) -> Result<TemplateTest, TemplateError> {
        PolicyTemplates::test(self, actor, definitions, text).await
    }
}
