//! The helpers around the built-in policy templates (design §8.23.2): listing and lookup, the
//! enrichment of a template with names a model discovers, the suggestion of templates for what a
//! user wants to block, and the test of a template's guardrails. A call to a model goes through
//! [`AssistModel`], whose production implementation runs it as a subcall of the caller's
//! organization (its system team), so it is admitted and billed like any call. A model's answer is data: names are cleaned and capped,
//! ids it invented are dropped, and a refused or failed call is reported in `warnings`, never as an
//! empty success.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use futures_util::future::BoxFuture;
use litellm_domain::authz::{Action, AdminResource, Decision, RoleScope, Target, authorize};
use litellm_domain::billing::UsageOrigin;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::{FailurePolicy, OnFail};
use litellm_domain::guardrails::input::{RequestFacts, ScanScope};
use litellm_domain::guardrails::mounts::{FrozenGuardrailSet, FrozenMember, MountSource};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::ids::{GuardrailId, OrgId};
use litellm_domain::integrations::IntegrationScope;
use litellm_domain::platform::policy::templates::{
    DEFAULT_ASSIST_MODEL, ENRICH_TEMPERATURE, Enrichment, MAX_COMPETITOR_NAMES, NO_MATCH_EXPLANATION,
    SUGGEST_TEMPERATURE, SUGGEST_TOOL_NAME, Suggestion, TESTABLE_GUARDRAIL, Template, TestAction,
    builtin, clean_name, discovery_prompt, enrich_definitions, find, guardrail_type,
    overall_action, parse_names, parse_variations, read_suggestion, refinement_prompt,
    suggest_system_prompt, suggest_tool_parameters, suggest_user_prompt, variations_prompt,
};
use litellm_ports::guardrail::{PiiVault, ResolvedGuardrail};
use litellm_ports::platform::{AgentOutbound, NetworkScope, OutboundCall, OutboundFailure};
use litellm_ports::tenancy::Actor;
use litellm_protocol::chat;
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedSender;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use url::Url;

use crate::config::SnapshotHandle;
use crate::guardrails::admin::trial_input;
use crate::guardrails::binder::RefusingModels;
use crate::guardrails::runner::{GuardrailInstance, GuardrailRunner, RequestModels, RunCtx};
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::PipelineServices;
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};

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

/// What an enrichment reports while it runs.
#[derive(Debug, Clone, PartialEq)]
pub enum EnrichEvent {
    Status(&'static str),
    Competitor(String),
    Done(Enriched),
    Failed(TemplateError),
}

fn announce(events: Option<&UnboundedSender<EnrichEvent>>, event: EnrichEvent) {
    if let Some(events) = events
        && events.send(event).is_err()
    {
        tracing::debug!("the stream of an enrichment has no reader any more");
    }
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

/// Why the remote list of templates could not be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SourceError {
    #[error("the destination is refused by the outbound policy")]
    Refused,
    #[error("the destination did not give the list")]
    Unreadable,
    #[error("the answer is not a list of templates")]
    Malformed,
}

/// Where a refreshed list of templates comes from.
pub trait TemplateSource: Send + Sync {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<Template>, SourceError>>;
}

/// Whether a configured remote source is used: an offline deployment serves the built-in set only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteMode {
    Refresh,
    Offline,
}

struct Remote {
    source: Arc<dyn TemplateSource>,
    mode: RemoteMode,
}

/// What a refresh did to the served list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// No source is configured, or the deployment is offline: nothing was fetched.
    Offline,
    Updated {
        templates: usize,
    },
    /// The fetch failed or its answer was unusable, so the list served before stays.
    Kept,
}

/// The one list both the listing and the lookups read: the built-in set until a refresh replaces
/// it as a whole.
struct Catalog(RwLock<Arc<[Template]>>);

impl Catalog {
    fn builtin() -> Catalog {
        Catalog(RwLock::new(Arc::from(builtin())))
    }

    fn current(&self) -> Arc<[Template]> {
        Arc::clone(&self.0.read().unwrap_or_else(PoisonError::into_inner))
    }

    fn replace(&self, templates: Vec<Template>) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = Arc::from(templates);
    }
}

/// A fetched list is served only when it is not empty and no id repeats, since a lookup of a
/// repeated id would be ambiguous.
fn usable(templates: &[Template]) -> bool {
    let mut seen = BTreeSet::new();
    !templates.is_empty()
        && templates
            .iter()
            .all(|template| !template.id.is_empty() && seen.insert(template.id.as_str()))
}

/// The template list read from `url` through the agent outbound seam, which refuses a private
/// address: the platform's own list is public data, never an internal one.
pub struct OutboundTemplateSource<O> {
    outbound: O,
    url: Url,
    timeout: Duration,
}

/// The most bytes of a template list that is read; a longer answer is refused, not cut.
const MAX_REMOTE_BYTES: usize = 8 * 1024 * 1024;

impl<O: AgentOutbound> OutboundTemplateSource<O> {
    pub fn new(outbound: O, url: Url, timeout: Duration) -> OutboundTemplateSource<O> {
        OutboundTemplateSource {
            outbound,
            url,
            timeout,
        }
    }
}

impl<O: AgentOutbound> TemplateSource for OutboundTemplateSource<O> {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<Template>, SourceError>> {
        Box::pin(async move {
            let call = OutboundCall {
                method: http::Method::GET,
                url: self.url.clone(),
                headers: Vec::new(),
                body: None,
                timeout: self.timeout,
                max_body_bytes: MAX_REMOTE_BYTES + 1,
                network: NetworkScope::PublicOnly,
            };
            let reply = self
                .outbound
                .send(&call)
                .await
                .map_err(|failure| match failure {
                    OutboundFailure::Refused => SourceError::Refused,
                    OutboundFailure::Unreachable | OutboundFailure::Timeout => {
                        SourceError::Unreadable
                    }
                })?;
            if reply.status != 200 {
                return Err(SourceError::Unreadable);
            }
            if reply.body.len() > MAX_REMOTE_BYTES {
                return Err(SourceError::Malformed);
            }
            serde_json::from_slice(&reply.body).map_err(|_| SourceError::Malformed)
        })
    }
}

pub struct PolicyTemplates<M, T> {
    model: M,
    tester: T,
    catalog: Catalog,
    remote: Option<Remote>,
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

/// The brand an enrichment is for: its template's parameter, a non-blank string.
fn brand_of<'a>(
    enrichment: &Enrichment,
    parameters: &'a Map<String, Value>,
) -> Result<&'a str, TemplateError> {
    parameters
        .get(&enrichment.parameter)
        .and_then(Value::as_str)
        .filter(|brand| !brand.trim().is_empty())
        .ok_or(TemplateError::Invalid("the brand parameter is required"))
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
        PolicyTemplates {
            model,
            tester,
            catalog: Catalog::builtin(),
            remote: None,
        }
    }

    /// Lets [`refresh`](Self::refresh) replace the built-in templates with the list `source`
    /// gives, unless the deployment is `Offline`.
    pub fn with_remote(
        mut self,
        source: Arc<dyn TemplateSource>,
        mode: RemoteMode,
    ) -> PolicyTemplates<M, T> {
        self.remote = Some(Remote { source, mode });
        self
    }

    /// Fetches the remote list and, when it is usable, serves it in place of the list served
    /// before. A failed or unusable fetch keeps that list (the built-in one at the start); an
    /// offline deployment never fetches.
    pub async fn refresh(&self) -> RefreshOutcome {
        let Some(Remote {
            source,
            mode: RemoteMode::Refresh,
        }) = &self.remote
        else {
            return RefreshOutcome::Offline;
        };
        match source.fetch().await {
            Ok(fetched) if usable(&fetched) => {
                let templates = fetched.len();
                self.catalog.replace(fetched);
                tracing::info!(event = "policy_templates_refreshed", templates);
                RefreshOutcome::Updated { templates }
            }
            Ok(_) => {
                tracing::warn!(
                    event = "policy_templates_refresh_unusable",
                    "the remote list is empty or repeats an id, the served list stays"
                );
                RefreshOutcome::Kept
            }
            Err(error) => {
                tracing::warn!(event = "policy_templates_refresh_failed", %error, "the served list stays");
                RefreshOutcome::Kept
            }
        }
    }

    /// Refreshes now and then every `interval` until `stop` is cancelled, so a list that changed
    /// upstream reaches this instance without a restart. The first refresh is immediate.
    pub async fn refresh_every(&self, interval: Duration, stop: &CancellationToken) {
        let mut ticker = tokio::time::interval(interval);
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                () = stop.cancelled() => return,
                _ = ticker.tick() => {}
            }
            self.refresh().await;
        }
    }

    /// The served templates, the one source of both the list and the lookups.
    pub fn list(&self, actor: &Actor) -> Result<Arc<[Template]>, TemplateError> {
        if !may_assist(actor) {
            return Err(TemplateError::Forbidden);
        }
        Ok(self.catalog.current())
    }

    pub fn get(&self, actor: &Actor, id: &str) -> Result<Template, TemplateError> {
        find(&self.list(actor)?, id)
            .cloned()
            .ok_or(TemplateError::NotFound)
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
        self.enrich_reporting(actor, request, None).await
    }

    /// Runs [`enrich`](Self::enrich) and reports its progress on `events`: the status of each
    /// stage, every competitor name once the names are known, and last the outcome, the finished
    /// enrichment or the error that ended it.
    pub async fn enrich_streamed(
        &self,
        actor: &Actor,
        request: EnrichRequest,
        events: UnboundedSender<EnrichEvent>,
    ) {
        let last = match self.enrich_reporting(actor, request, Some(&events)).await {
            Ok(enriched) => EnrichEvent::Done(enriched),
            Err(error) => EnrichEvent::Failed(error),
        };
        announce(Some(&events), last);
    }

    /// The checks of an enrichment request, in the reference's order (`_validate_enrichment_request`):
    /// the caller may assist, the template exists and supports enrichment, at most
    /// `MAX_COMPETITOR_NAMES` names are listed and the brand parameter is given. The streamed route
    /// runs them before it opens the stream, so a refusal is a status, not an `error` event.
    pub fn check_enrich(
        &self,
        actor: &Actor,
        request: &EnrichRequest,
    ) -> Result<Template, TemplateError> {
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
        brand_of(enrichment, &request.parameters)?;
        Ok(template)
    }

    async fn enrich_reporting(
        &self,
        actor: &Actor,
        request: EnrichRequest,
        events: Option<&UnboundedSender<EnrichEvent>>,
    ) -> Result<Enriched, TemplateError> {
        let template = self.check_enrich(actor, &request)?;
        let enrichment = template
            .llm_enrichment
            .as_ref()
            .ok_or(TemplateError::NoEnrichment)?;
        let brand = brand_of(enrichment, &request.parameters)?;
        let model = request.model.as_deref().unwrap_or(DEFAULT_ASSIST_MODEL);
        let mut warnings = Vec::new();
        let given: Vec<String> = request
            .competitors
            .iter()
            .flatten()
            .filter_map(|name| clean_name(name))
            .collect();
        announce(events, EnrichEvent::Status("discovering_competitors"));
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
        for name in &competitors {
            announce(events, EnrichEvent::Competitor(name.clone()));
        }
        announce(events, EnrichEvent::Status("generating_variations"));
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
                    system: Some(suggest_system_prompt(&templates)),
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
            Some(arguments) => read_suggestion(&arguments, &templates),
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
    fn list(&self, actor: &Actor) -> Result<Arc<[Template]>, TemplateError>;

    fn get(&self, actor: &Actor, id: &str) -> Result<Template, TemplateError>;

    /// The checks of an enrichment request, run before any model is asked.
    fn check_enrich(&self, actor: &Actor, request: &EnrichRequest) -> Result<(), TemplateError>;

    fn enrich(
        &self,
        actor: &Actor,
        request: EnrichRequest,
    ) -> impl std::future::Future<Output = Result<Enriched, TemplateError>> + Send;

    fn enrich_streamed(
        &self,
        actor: &Actor,
        request: EnrichRequest,
        events: UnboundedSender<EnrichEvent>,
    ) -> impl std::future::Future<Output = ()> + Send;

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
    fn list(&self, actor: &Actor) -> Result<Arc<[Template]>, TemplateError> {
        PolicyTemplates::list(self, actor)
    }

    fn get(&self, actor: &Actor, id: &str) -> Result<Template, TemplateError> {
        PolicyTemplates::get(self, actor, id)
    }

    fn check_enrich(&self, actor: &Actor, request: &EnrichRequest) -> Result<(), TemplateError> {
        PolicyTemplates::check_enrich(self, actor, request).map(|_| ())
    }

    async fn enrich(
        &self,
        actor: &Actor,
        request: EnrichRequest,
    ) -> Result<Enriched, TemplateError> {
        PolicyTemplates::enrich(self, actor, request).await
    }

    async fn enrich_streamed(
        &self,
        actor: &Actor,
        request: EnrichRequest,
        events: UnboundedSender<EnrichEvent>,
    ) {
        PolicyTemplates::enrich_streamed(self, actor, request, events).await;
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

/// The organization an assist call is booked to. The caller of an admin route carries no team, so
/// the call runs as the system team of the one organization the caller has a grant in, or of the
/// platform for a platform administrator. A caller with grants in several organizations and none
/// on the platform names none, and no call is made on a guess.
fn assist_org(actor: &Actor) -> Result<Option<OrgId>, ()> {
    let platform = Target::default();
    if authorize(
        &actor.subject,
        &Action::Test(AdminResource::Policies),
        &platform,
    ) == Decision::Allow
    {
        return Ok(None);
    }
    let mut orgs = actor_orgs(actor);
    orgs.sort();
    orgs.dedup();
    match orgs.as_slice() {
        [only] => Ok(Some(*only)),
        _ => Err(()),
    }
}

/// The chat request of an assist call: the system and user messages, and the one tool the model
/// is forced to call, when there is one.
fn chat_request(request: &AssistRequest) -> Result<chat::Request, AssistFailure> {
    let mut messages = Vec::with_capacity(2);
    if let Some(system) = &request.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    messages.push(json!({"role": "user", "content": request.user}));
    let mut body = serde_json::Map::new();
    body.insert("model".to_owned(), json!(request.model));
    body.insert("messages".to_owned(), json!(messages));
    body.insert("temperature".to_owned(), json!(request.temperature));
    if let Some(tool) = &request.tool {
        body.insert(
            "tools".to_owned(),
            json!([{
                "type": "function",
                "function": {"name": tool.name, "parameters": tool.parameters},
            }]),
        );
        body.insert(
            "tool_choice".to_owned(),
            json!({"type": "function", "function": {"name": tool.name}}),
        );
    }
    serde_json::from_value(Value::Object(body)).map_err(|error| {
        tracing::error!(event = "policy_assist_request_invalid", %error);
        AssistFailure::Failed
    })
}

/// The production [`AssistModel`]: a subcall through the inference pipeline, so it is admitted,
/// budgeted and billed like any call, under the origin `policy_template_assist`.
pub struct SubCallAssist<A: ApiAuthentication> {
    runner: SubCallRunner<A>,
    snapshot: SnapshotHandle,
    timeout: Duration,
}

impl<A: ApiAuthentication + 'static> SubCallAssist<A> {
    pub fn new(
        services: Arc<PipelineServices<A>>,
        snapshot: SnapshotHandle,
        timeout: Duration,
    ) -> SubCallAssist<A> {
        SubCallAssist {
            runner: SubCallRunner::new(services),
            snapshot,
            timeout,
        }
    }
}

impl<A: ApiAuthentication + 'static> AssistModel for SubCallAssist<A> {
    fn ask<'a>(
        &'a self,
        actor: &'a Actor,
        request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>> {
        Box::pin(async move {
            let org = assist_org(actor).map_err(|()| {
                tracing::warn!(
                    event = "policy_assist_org_ambiguous",
                    "the caller has grants in several organizations and none on the platform"
                );
                AssistFailure::Failed
            })?;
            let snapshot = self.snapshot.load();
            let parent = SubCallParent::system(
                &snapshot,
                org,
                UsageOrigin::PolicyTemplateAssist,
                CancellationToken::new(),
                Instant::now() + self.timeout,
            )
            .map_err(|error| {
                tracing::error!(event = "policy_assist_no_system_team", %error);
                AssistFailure::Failed
            })?;
            let forced_tool = request.tool.is_some();
            let chat = chat_request(&request)?;
            let opts = SubCallOpts {
                timeout: self.timeout,
                shape: SubCallShape::Independent,
            };
            match self.runner.chat(&parent, chat, opts).await {
                Ok(reply) => Ok(AssistReply {
                    text: reply.text,
                    tool_arguments: reply.tool_arguments,
                }),
                Err(SubCallError::BudgetDenied(_)) => Err(AssistFailure::BudgetDenied),
                Err(SubCallError::Internal("rejected")) if forced_tool => {
                    Err(AssistFailure::ToolsUnsupported)
                }
                Err(error) => {
                    tracing::warn!(event = "policy_assist_failed", %error);
                    Err(AssistFailure::Failed)
                }
            }
        })
    }
}

const CONTENT_FILTER_DRIVER: &str = "litellm_content_filter";

/// The production [`DefinitionTester`]: the definition's `litellm_params` configure a content
/// filter instance that the request path's runner runs over the text. It calls no model, bills
/// nothing and stores nothing.
pub struct ContentFilterTester {
    runner: Arc<GuardrailRunner>,
    default_timeout: Duration,
}

impl ContentFilterTester {
    pub fn new(runner: Arc<GuardrailRunner>, default_timeout: Duration) -> ContentFilterTester {
        ContentFilterTester {
            runner,
            default_timeout,
        }
    }

    fn instance(&self, params: &Value) -> Result<GuardrailInstance, &'static str> {
        Ok(GuardrailInstance {
            cfg: ResolvedGuardrail {
                id: GuardrailId::new(Ulid::nil()),
                driver: CONTENT_FILTER_DRIVER.to_owned(),
                config: params.clone(),
                secrets: Default::default(),
            },
            scope: IntegrationScope::Global,
            endpoint: None,
            credential: None,
            failure: FailurePolicy::new(OnFail::Closed, OnFail::Closed, self.default_timeout, 0)
                .map_err(|_| "the failure policy is invalid")?,
            scan: ScanScope::from_params(params).map_err(|_| "the scan scope is invalid")?,
            models: RequestModels(Arc::new(RefusingModels)),
            request: RequestFacts::default(),
            vault: PiiVault::default(),
        })
    }

    async fn judge(&self, params: &Value, text: &str) -> (TestAction, String, String) {
        let mode = params
            .get("mode")
            .and_then(Value::as_str)
            .and_then(|mode| Mode::from_str(mode).ok())
            .unwrap_or(Mode::PreCall);
        let instance = match self.instance(params) {
            Ok(instance) => instance,
            Err(reason) => return (TestAction::Error, text.to_owned(), reason.to_owned()),
        };
        let id = instance.cfg.id;
        let input = trial_input(&[text.to_owned()], mode, id);
        let set = FrozenGuardrailSet::single(FrozenMember {
            guardrail: id,
            sources: vec![MountSource::Request],
            priority: 0,
            run_in_parallel: false,
            scan_raw_request: false,
        });
        let instances = BTreeMap::from([(id, instance)]);
        let outcome = self
            .runner
            .run(
                &set,
                mode,
                &input,
                &RunCtx {
                    instances: &instances,
                    streaming: false,
                },
            )
            .await;
        match outcome.verdict {
            Err(_) => (
                TestAction::Error,
                text.to_owned(),
                "the guardrail could not judge the text".to_owned(),
            ),
            Ok(Verdict::Block(blocked)) => (TestAction::Blocked, text.to_owned(), blocked.reason),
            Ok(Verdict::Route(_)) => (
                TestAction::Error,
                text.to_owned(),
                "the guardrail asked for a route, which a test cannot follow".to_owned(),
            ),
            Ok(verdict) => match outcome.edits.as_ref().and_then(|edits| edits.texts.first()) {
                Some(edited) => (
                    TestAction::Masked,
                    edited.text.clone(),
                    "the text was masked".to_owned(),
                ),
                None => (
                    TestAction::Passed,
                    text.to_owned(),
                    if matches!(verdict, Verdict::Flag(_)) {
                        "the text was flagged".to_owned()
                    } else {
                        String::new()
                    },
                ),
            },
        }
    }
}

impl DefinitionTester for ContentFilterTester {
    fn run<'a>(&'a self, definition: &'a Value, text: &'a str) -> BoxFuture<'a, TestEntry> {
        Box::pin(async move {
            let guardrail = definition
                .get("guardrail_name")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_owned();
            let (action, output, details) = match definition.get("litellm_params") {
                Some(params) if params.is_object() => self.judge(params, text).await,
                _ => (
                    TestAction::Error,
                    text.to_owned(),
                    "the definition has no litellm_params".to_owned(),
                ),
            };
            TestEntry {
                guardrail,
                action,
                output,
                details,
            }
        })
    }
}
