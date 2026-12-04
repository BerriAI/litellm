//! The template helpers over a typed stand-in for the model call (plan P9 Task 13b, design
//! §8.23.2): what a model answers is data, a refused or failed call is reported and never an empty
//! success, and the caller is who the call is made for. The stand-in only returns the text a test
//! gives it; the billing of the call is the adapter's, which Task 54 wires.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::policy::templates::{
    AssistFailure, AssistModel, AssistReply, AssistRequest, DefinitionTester, EnrichEvent,
    EnrichRequest, OutboundTemplateSource, PolicyTemplates, RefreshOutcome, RemoteMode,
    SourceError, SuggestRequest, TemplateError, TemplateSource, TestEntry,
};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, UserId};
use litellm_domain::platform::policy::templates::{Template, TestAction, builtin};
use litellm_ports::platform::{
    AgentOutbound, NetworkScope, OutboundCall, OutboundFailure, OutboundReply,
};
use litellm_ports::tenancy::Actor;
use serde_json::{Map, Value, json};
use ulid::Ulid;

struct Scripted {
    replies: Mutex<VecDeque<Result<AssistReply, AssistFailure>>>,
    seen: Mutex<Vec<(String, AssistRequest)>>,
}

impl Scripted {
    fn of(replies: Vec<Result<AssistReply, AssistFailure>>) -> Scripted {
        Scripted {
            replies: Mutex::new(replies.into()),
            seen: Mutex::new(Vec::new()),
        }
    }

    fn text(text: &str) -> Result<AssistReply, AssistFailure> {
        Ok(AssistReply {
            text: text.to_owned(),
            tool_arguments: None,
        })
    }

    fn requests(&self) -> Vec<(String, AssistRequest)> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl AssistModel for &Scripted {
    fn ask<'a>(
        &'a self,
        actor: &'a Actor,
        request: AssistRequest,
    ) -> BoxFuture<'a, Result<AssistReply, AssistFailure>> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((actor.audit_id.clone(), request));
        let next = self
            .replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or(Err(AssistFailure::Failed));
        Box::pin(std::future::ready(next))
    }
}

fn actor(role: Role, scope: RoleScope) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants: vec![RoleGrant { role, scope }],
        },
        audit_id: user.to_string(),
    }
}

fn org_admin() -> Actor {
    actor(Role::OrgAdmin, RoleScope::Org(OrgId::new(Ulid::new())))
}

fn enrichable() -> &'static str {
    builtin()
        .iter()
        .find(|template| template.llm_enrichment.is_some())
        .map(|template| template.id.as_str())
        .unwrap()
}

fn request(competitors: Option<Vec<String>>, instruction: Option<&str>) -> EnrichRequest {
    let template = builtin()
        .iter()
        .find(|template| template.id == enrichable())
        .unwrap();
    let mut parameters = Map::new();
    parameters.insert(
        template.llm_enrichment.as_ref().unwrap().parameter.clone(),
        Value::String("Acme".to_owned()),
    );
    EnrichRequest {
        template_id: template.id.clone(),
        parameters,
        model: None,
        competitors,
        instruction: instruction.map(str::to_owned),
    }
}

#[tokio::test]
async fn llm_output_is_treated_as_data_capped_at_100_names_and_deduplicated_case_insensitively() {
    let many: String = (0..150)
        .map(|n| format!("Rival {n}\nrival {n}\n"))
        .collect();
    let model = Scripted::of(vec![Scripted::text(&many), Scripted::text("")]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let enriched = service
        .enrich(&org_admin(), request(None, None))
        .await
        .unwrap();
    assert_eq!(enriched.competitors.len(), 100);
    assert_eq!(enriched.competitors[0], "Rival 0");
    assert!(enriched.warnings.is_empty());
    assert!(enriched.definitions.iter().any(|definition| {
        definition["litellm_params"]["blocked_words"]
            .as_array()
            .is_some_and(|words| !words.is_empty())
    }));
}

#[tokio::test]
async fn enrich_failure_returns_empty_with_warnings() {
    let model = Scripted::of(vec![Err(AssistFailure::Failed)]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let enriched = service
        .enrich(&org_admin(), request(None, None))
        .await
        .unwrap();
    assert!(enriched.competitors.is_empty());
    assert!(enriched.variations.is_empty());
    assert_eq!(
        enriched.warnings.len(),
        1,
        "the variations call is not made without names"
    );
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn enrich_budget_denial_surfaces_in_warnings_and_is_not_an_empty_success() {
    let model = Scripted::of(vec![
        Scripted::text("Alpha Air\nBeta Jet"),
        Err(AssistFailure::BudgetDenied),
    ]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let enriched = service
        .enrich(&org_admin(), request(None, None))
        .await
        .unwrap();
    assert_eq!(enriched.competitors, ["Alpha Air", "Beta Jet"]);
    assert!(enriched.variations.is_empty());
    assert_eq!(enriched.warnings.len(), 1);
    assert!(
        enriched.warnings[0].contains("budget_denied"),
        "{:?}",
        enriched.warnings
    );

    let denied = Scripted::of(vec![Err(AssistFailure::BudgetDenied)]);
    let service = PolicyTemplates::new(&denied, Fixed(Vec::new()));
    let enriched = service
        .enrich(&org_admin(), request(None, None))
        .await
        .unwrap();
    assert!(enriched.competitors.is_empty());
    assert!(enriched.warnings[0].contains("budget_denied"));
}

#[tokio::test]
async fn enrich_with_a_list_and_an_instruction_keeps_the_list_and_adds_only_new_names() {
    let model = Scripted::of(vec![
        Scripted::text("alpha air\nGamma Jet"),
        Scripted::text("Alpha Air: Alfa Air\nGamma Jet: Gama"),
    ]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let enriched = service
        .enrich(
            &org_admin(),
            request(
                Some(vec!["Alpha Air".to_owned(), "Beta Jet".to_owned()]),
                Some("add one more"),
            ),
        )
        .await
        .unwrap();
    assert_eq!(enriched.competitors, ["Alpha Air", "Beta Jet", "Gamma Jet"]);
    assert_eq!(enriched.variations["Alpha Air"], ["Alfa Air"]);
    let asked = model.requests();
    assert!(asked[0].1.user.contains("User instruction: add one more"));

    let plain = Scripted::of(vec![Scripted::text("")]);
    let service = PolicyTemplates::new(&plain, Fixed(Vec::new()));
    let enriched = service
        .enrich(
            &org_admin(),
            request(Some(vec!["Alpha Air".to_owned()]), None),
        )
        .await
        .unwrap();
    assert_eq!(enriched.competitors, ["Alpha Air"]);
    assert_eq!(
        plain.requests().len(),
        1,
        "a list without an instruction is only given variations"
    );
}

#[tokio::test]
async fn enrich_and_suggest_bill_the_callers_team_with_policy_template_assist_origin() {
    let caller = org_admin();
    let model = Scripted::of(vec![
        Scripted::text("Alpha Air"),
        Scripted::text(""),
        Ok(AssistReply::default()),
    ]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    service.enrich(&caller, request(None, None)).await.unwrap();
    service
        .suggest(
            &caller,
            SuggestRequest {
                examples: Vec::new(),
                description: "x".to_owned(),
                model: None,
            },
        )
        .await
        .unwrap();
    let asked = model.requests();
    assert_eq!(asked.len(), 3);
    assert!(
        asked.iter().all(|(who, _)| *who == caller.audit_id),
        "every call is made for the caller, never for the gateway"
    );
}

#[tokio::test]
async fn suggest_drops_template_ids_the_model_invented() {
    let real = builtin()[0].id.clone();
    let arguments = json!({
        "selected_templates": [
            {"template_id": real, "reason": "fits"},
            {"template_id": "made-up", "reason": "no"}
        ],
        "explanation": "why"
    })
    .to_string();
    let model = Scripted::of(vec![Ok(AssistReply {
        text: String::new(),
        tool_arguments: Some(arguments),
    })]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let suggestion = service
        .suggest(
            &org_admin(),
            SuggestRequest {
                examples: vec!["attack".to_owned()],
                description: String::new(),
                model: Some("some-model".to_owned()),
            },
        )
        .await
        .unwrap();
    assert_eq!(suggestion.selected_templates.len(), 1);
    assert_eq!(suggestion.selected_templates[0].template_id, real);
    let (_, sent) = &model.requests()[0];
    assert_eq!(sent.model, "some-model");
    assert_eq!(sent.temperature, 0.2);
    assert_eq!(sent.tool.as_ref().unwrap().name, "select_policy_templates");
    assert!(
        sent.system
            .as_ref()
            .unwrap()
            .contains("Available templates")
    );

    let none = Scripted::of(vec![Ok(AssistReply::default())]);
    let service = PolicyTemplates::new(&none, Fixed(Vec::new()));
    let suggestion = service
        .suggest(
            &org_admin(),
            SuggestRequest {
                examples: Vec::new(),
                description: String::new(),
                model: None,
            },
        )
        .await
        .unwrap();
    assert!(suggestion.selected_templates.is_empty());
    assert_eq!(
        suggestion.explanation,
        "No templates could be matched to your requirements."
    );
}

#[tokio::test]
async fn suggest_without_tools_capability_is_400_and_a_denied_call_is_an_error() {
    let request = || SuggestRequest {
        examples: Vec::new(),
        description: "x".to_owned(),
        model: None,
    };
    let model = Scripted::of(vec![Err(AssistFailure::ToolsUnsupported)]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    assert_eq!(
        service.suggest(&org_admin(), request()).await.unwrap_err(),
        TemplateError::ToolsUnsupported
    );
    let model = Scripted::of(vec![Err(AssistFailure::BudgetDenied)]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    assert_eq!(
        service.suggest(&org_admin(), request()).await.unwrap_err(),
        TemplateError::BudgetDenied
    );
}

#[tokio::test]
async fn template_helpers_need_policy_test_permission_and_validate_their_input() {
    let model = Scripted::of(Vec::new());
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let member = actor(Role::Member, RoleScope::Org(OrgId::new(Ulid::new())));
    assert_eq!(service.list(&member).unwrap_err(), TemplateError::Forbidden);
    assert_eq!(
        service
            .enrich(&member, request(None, None))
            .await
            .unwrap_err(),
        TemplateError::Forbidden
    );
    assert!(service.list(&org_admin()).is_ok());
    assert!(
        service
            .list(&actor(Role::PlatformAdmin, RoleScope::Platform))
            .is_ok()
    );

    let admin = org_admin();
    assert_eq!(
        service
            .enrich(
                &admin,
                EnrichRequest {
                    template_id: "no-such-template".to_owned(),
                    ..request(None, None)
                },
            )
            .await
            .unwrap_err(),
        TemplateError::NotFound
    );
    let plain = builtin()
        .iter()
        .find(|template| template.llm_enrichment.is_none())
        .unwrap();
    assert_eq!(
        service
            .enrich(
                &admin,
                EnrichRequest {
                    template_id: plain.id.clone(),
                    ..request(None, None)
                },
            )
            .await
            .unwrap_err(),
        TemplateError::NoEnrichment
    );
    assert!(matches!(
        service
            .enrich(
                &admin,
                EnrichRequest {
                    parameters: Map::new(),
                    ..request(None, None)
                }
            )
            .await
            .unwrap_err(),
        TemplateError::Invalid(_)
    ));
    let too_many: Vec<String> = (0..101).map(|n| format!("Rival {n}")).collect();
    assert!(matches!(
        service
            .enrich(&admin, request(Some(too_many), None))
            .await
            .unwrap_err(),
        TemplateError::Invalid(_)
    ));
    assert!(
        model.requests().is_empty(),
        "a refused request reaches no model"
    );
}

struct Fixed(Vec<(&'static str, TestAction)>);

impl DefinitionTester for Fixed {
    fn run<'a>(&'a self, definition: &'a Value, text: &'a str) -> BoxFuture<'a, TestEntry> {
        let name = definition["guardrail_name"].as_str().unwrap_or_default();
        let action = self
            .0
            .iter()
            .find(|(candidate, _)| *candidate == name)
            .map_or(TestAction::Passed, |(_, action)| *action);
        Box::pin(std::future::ready(TestEntry {
            guardrail: name.to_owned(),
            action,
            output: text.to_owned(),
            details: String::new(),
        }))
    }
}

#[tokio::test]
async fn test_runs_only_content_filters_and_folds_to_the_worst_action() {
    let model = Scripted::of(Vec::new());
    let tester = Fixed(vec![
        ("one", TestAction::Masked),
        ("two", TestAction::Passed),
    ]);
    let service = PolicyTemplates::new(&model, tester);
    let definitions = vec![
        json!({"guardrail_name": "one", "litellm_params": {"guardrail": "litellm_content_filter"}}),
        json!({"guardrail_name": "two", "litellm_params": {"guardrail": "litellm_content_filter"}}),
        json!({"guardrail_name": "vendor", "litellm_params": {"guardrail": "some_vendor"}}),
    ];
    let outcome = service
        .test(&org_admin(), &definitions, "text")
        .await
        .unwrap();
    assert_eq!(outcome.overall, TestAction::Masked);
    assert_eq!(
        outcome.results.iter().map(|r| r.action).collect::<Vec<_>>(),
        [
            TestAction::Masked,
            TestAction::Passed,
            TestAction::Unsupported
        ]
    );
    assert!(outcome.results[2].details.contains("some_vendor"));

    let only_vendor = service
        .test(&org_admin(), &definitions[2..], "text")
        .await
        .unwrap();
    assert_eq!(only_vendor.overall, TestAction::Unsupported);
}

struct Remote(Mutex<Vec<Result<Vec<Template>, SourceError>>>, Mutex<u32>);

impl Remote {
    fn answering(answer: Result<Vec<Template>, SourceError>) -> std::sync::Arc<Remote> {
        std::sync::Arc::new(Remote(Mutex::new(vec![answer]), Mutex::new(0)))
    }

    fn fetches(&self) -> u32 {
        *self.1.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl TemplateSource for Remote {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<Template>, SourceError>> {
        *self.1.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        let answer = self
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or(Err(SourceError::Unreadable));
        Box::pin(std::future::ready(answer))
    }
}

fn one_template(id: &str) -> Template {
    Template {
        id: id.to_owned(),
        ..builtin()[0].clone()
    }
}

#[tokio::test]
async fn remote_refresh_failure_falls_back_to_builtin_and_offline_never_fetches() {
    let model = Scripted::of(Vec::new());
    for failure in [
        SourceError::Unreadable,
        SourceError::Malformed,
        SourceError::Refused,
    ] {
        let remote = Remote::answering(Err(failure));
        let service = PolicyTemplates::new(&model, Fixed(Vec::new()))
            .with_remote(remote.clone(), RemoteMode::Refresh);
        assert_eq!(service.refresh().await, RefreshOutcome::Kept);
        assert_eq!(service.list(&org_admin()).unwrap().len(), builtin().len());
    }
    let empty = Remote::answering(Ok(Vec::new()));
    let service =
        PolicyTemplates::new(&model, Fixed(Vec::new())).with_remote(empty, RemoteMode::Refresh);
    assert_eq!(service.refresh().await, RefreshOutcome::Kept);
    let repeated = Remote::answering(Ok(vec![one_template("x"), one_template("x")]));
    let service =
        PolicyTemplates::new(&model, Fixed(Vec::new())).with_remote(repeated, RemoteMode::Refresh);
    assert_eq!(service.refresh().await, RefreshOutcome::Kept);
    assert_eq!(service.list(&org_admin()).unwrap().len(), builtin().len());

    let offline = Remote::answering(Ok(vec![one_template("remote-only")]));
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()))
        .with_remote(offline.clone(), RemoteMode::Offline);
    assert_eq!(service.refresh().await, RefreshOutcome::Offline);
    assert_eq!(offline.fetches(), 0);
    assert_eq!(
        service.get(&org_admin(), "remote-only").unwrap_err(),
        TemplateError::NotFound
    );
    let none = PolicyTemplates::new(&model, Fixed(Vec::new()));
    assert_eq!(none.refresh().await, RefreshOutcome::Offline);
}

#[tokio::test]
async fn remote_refresh_replaces_the_list_and_lookups_read_the_same_list() {
    let model = Scripted::of(Vec::new());
    let remote = Remote::answering(Ok(vec![one_template("remote-only")]));
    let service =
        PolicyTemplates::new(&model, Fixed(Vec::new())).with_remote(remote, RemoteMode::Refresh);
    assert_eq!(
        service.refresh().await,
        RefreshOutcome::Updated { templates: 1 }
    );
    let admin = org_admin();
    assert_eq!(service.list(&admin).unwrap().len(), 1);
    assert_eq!(
        service.get(&admin, "remote-only").unwrap().id,
        "remote-only"
    );
    assert_eq!(
        service.get(&admin, &builtin()[0].id).unwrap_err(),
        TemplateError::NotFound
    );
}

struct PublicOnlyRefusing;

impl AgentOutbound for PublicOnlyRefusing {
    fn send<'a>(
        &'a self,
        call: &'a OutboundCall,
    ) -> BoxFuture<'a, Result<OutboundReply, OutboundFailure>> {
        let public_only = call.network == NetworkScope::PublicOnly;
        Box::pin(std::future::ready(if public_only {
            Err(OutboundFailure::Refused)
        } else {
            Ok(OutboundReply {
                status: 200,
                body: bytes::Bytes::from_static(b"[]"),
            })
        }))
    }
}

#[tokio::test]
async fn remote_refresh_to_private_range_is_refused() {
    let source = OutboundTemplateSource::new(
        PublicOnlyRefusing,
        "http://10.0.0.5/templates.json".parse().unwrap(),
        std::time::Duration::from_secs(1),
    );
    assert_eq!(source.fetch().await.unwrap_err(), SourceError::Refused);
}

#[tokio::test]
async fn enrich_stream_reports_status_competitors_and_the_outcome_last() {
    let model = Scripted::of(vec![Scripted::text("Rival A\nRival B"), Scripted::text("")]);
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()));
    let (events, mut received) = tokio::sync::mpsc::unbounded_channel();
    service
        .enrich_streamed(&org_admin(), request(None, None), events)
        .await;
    let mut seen = Vec::new();
    while let Some(event) = received.recv().await {
        seen.push(event);
    }
    assert_eq!(
        seen.first(),
        Some(&EnrichEvent::Status("discovering_competitors"))
    );
    let names: Vec<&str> = seen
        .iter()
        .filter_map(|event| match event {
            EnrichEvent::Competitor(name) => Some(name.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(names, ["Rival A", "Rival B"]);
    assert!(matches!(seen.last(), Some(EnrichEvent::Done(_))));

    let (events, mut received) = tokio::sync::mpsc::unbounded_channel();
    service
        .enrich_streamed(
            &actor(Role::Member, RoleScope::Org(OrgId::new(Ulid::new()))),
            request(None, None),
            events,
        )
        .await;
    assert_eq!(
        received.recv().await,
        Some(EnrichEvent::Failed(TemplateError::Forbidden))
    );
}

struct Sequence {
    answers: Mutex<VecDeque<Result<Vec<Template>, SourceError>>>,
    fetches: Mutex<u32>,
}

impl Sequence {
    fn fetched(&self) -> u32 {
        *self.fetches.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl TemplateSource for Sequence {
    fn fetch(&self) -> BoxFuture<'_, Result<Vec<Template>, SourceError>> {
        *self.fetches.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        let next = self
            .answers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or(Err(SourceError::Unreadable));
        Box::pin(std::future::ready(next))
    }
}

#[tokio::test]
async fn periodic_refresh_fetches_again_each_interval_keeps_the_list_on_failure_and_stops() {
    let source = std::sync::Arc::new(Sequence {
        answers: Mutex::new(VecDeque::from([
            Err(SourceError::Unreadable),
            Ok(vec![one_template("remote-only")]),
        ])),
        fetches: Mutex::new(0),
    });
    let model = Scripted::of(Vec::new());
    let service = PolicyTemplates::new(&model, Fixed(Vec::new()))
        .with_remote(source.clone(), RemoteMode::Refresh);
    let stop = tokio_util::sync::CancellationToken::new();
    let admin = org_admin();
    let watcher = async {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while service.get(&admin, "remote-only").is_err() {
            assert!(
                std::time::Instant::now() < deadline,
                "the list was never refreshed"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(
            source.fetched() >= 2,
            "the failed first fetch did not stop the loop"
        );
        stop.cancel();
    };
    tokio::join!(
        service.refresh_every(std::time::Duration::from_millis(20), &stop),
        watcher
    );
    let after = source.fetched();
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert_eq!(source.fetched(), after, "no fetch after the stop");
}
