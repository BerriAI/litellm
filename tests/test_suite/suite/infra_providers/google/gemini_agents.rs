//! Gemini managed agents (design §8.18 `/v1beta/agents`): the requests the gemini adapter sends
//! for an agent and its versions and how it reads the answers. The upstream is the `Upstream` of
//! the parent module (narrow D2 exception); the bodies follow the Python reference
//! `litellm/llms/gemini/agents/transformation.py` and are not claimed to be recorded. The `live_*`
//! cases at the end are the real-API checks (live debts in `docs/parity/live_debts.toml`).

use litellm_ports::provider::{Created, DeleteOutcome, GeminiAgentsProvider, ProviderResourceRef};
use litellm_protocol::gemini_agents::{Agent, AgentVersions, CreateRequest, VersionsPage};
use litellm_test_suite::live;

use super::*;

const AGENTS: &str = "/v1beta/agents";

/// The one id every adapter of this module draws, so a static reply can name it.
struct OneUlid;

impl IdGen for OneUlid {
    fn ulid(&self) -> Ulid {
        Ulid::from_parts(1, 2)
    }
}

fn gateway_id() -> String {
    format!(
        "litellm-{}",
        Ulid::from_parts(1, 2).to_string().to_lowercase()
    )
}

fn adapter() -> GeminiAdapter {
    GeminiAdapter::new(GoogleDeps {
        ids: Arc::new(OneUlid),
        ..deps()
    })
}

fn route(method: &'static str, path: &str, reply: Reply) -> Route {
    Route {
        method,
        path: path.to_owned(),
        query: None,
        reply,
    }
}

fn agent_path(id: &str) -> String {
    format!("{AGENTS}/{id}")
}

fn request(body: Value) -> CreateRequest {
    serde_json::from_value(body).unwrap()
}

async fn create(target: &Target, body: Value) -> Result<Created<Agent>, UpstreamError> {
    let (view, span, creds) = (target.view(), tracing::Span::none(), api_key());
    GeminiAgentsProvider::create_on(&adapter(), call(request(body), &view, &creds, &span)).await
}

async fn get(target: &Target, id: &str) -> Result<Agent, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    GeminiAgentsProvider::get_on(&adapter(), &view, &creds, &ProviderResourceRef::new(id)).await
}

async fn delete(target: &Target, id: &str) -> Result<DeleteOutcome, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    GeminiAgentsProvider::delete_on(&adapter(), &view, &creds, &ProviderResourceRef::new(id)).await
}

async fn versions(
    target: &Target,
    id: &str,
    page: &VersionsPage,
) -> Result<AgentVersions, UpstreamError> {
    let (view, creds) = (target.view(), api_key());
    GeminiAgentsProvider::versions_on(
        &adapter(),
        &view,
        &creds,
        &ProviderResourceRef::new(id),
        page,
    )
    .await
}

fn class_and_sent(error: &UpstreamError) -> (UpstreamErrorClass, bool) {
    (error.class, error.sent)
}

fn key_of(request: &Captured) -> &str {
    request.headers["x-goog-api-key"].to_str().unwrap()
}

#[tokio::test]
async fn agent_create_sends_the_gateway_id_with_the_deployment_key_and_keeps_the_answer() {
    let id = gateway_id();
    let upstream = Upstream::routed(vec![route(
        "POST",
        AGENTS,
        Reply::json(
            200,
            &json!({"id": id, "description": "triage", "createTime": "2026-12-05T00:00:00Z"}),
        ),
    )])
    .await;
    let created = create(
        &Target::gemini(&upstream.base()),
        json!({"description": "triage", "system_instruction": "be brief",
               "base_agent": "deep-research", "tools": [{"google_search": {}}]}),
    )
    .await
    .unwrap();
    let sent = upstream.only_request();
    assert_eq!((sent.method.as_str(), sent.path.as_str()), ("POST", AGENTS));
    assert_eq!(key_of(&sent), API_KEY);
    assert_eq!(
        sent.body,
        json!({"id": id, "description": "triage", "system_instruction": "be brief",
               "base_agent": "deep-research", "tools": [{"google_search": {}}]})
    );
    assert_eq!(created.reference.expose(), id);
    assert_eq!(created.view.id.as_deref(), Some(id.as_str()));
    assert_eq!(created.view.extra["createTime"], "2026-12-05T00:00:00Z");
}

#[tokio::test]
async fn agent_create_with_a_client_id_name_or_unknown_field_is_refused_unsent() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = Target::gemini(&upstream.base());
    for body in [
        json!({"id": "litellm-mine"}),
        json!({"name": "agents/theirs"}),
        json!({"description": "x", "display_name": "x"}),
    ] {
        let error = create(&target, body.clone()).await.unwrap_err();
        assert_eq!(
            class_and_sent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{body}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn agent_create_answer_naming_another_id_is_malformed() {
    let upstream = Upstream::routed(vec![route(
        "POST",
        AGENTS,
        Reply::json(200, &json!({"id": "someone-else"})),
    )])
    .await;
    let error = create(&Target::gemini(&upstream.base()), json!({}))
        .await
        .unwrap_err();
    assert_eq!(class_and_sent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn agent_get_reads_the_agent_by_its_id_and_refuses_an_answer_for_another() {
    let id = gateway_id();
    let upstream = Upstream::routed(vec![route(
        "GET",
        &agent_path(&id),
        Reply::json(200, &json!({"id": id, "state": "ACTIVE"})),
    )])
    .await;
    let target = Target::gemini(&upstream.base());
    let agent = get(&target, &id).await.unwrap();
    assert_eq!(agent.id.as_deref(), Some(id.as_str()));
    assert_eq!(agent.extra["state"], "ACTIVE");
    assert_eq!(key_of(&upstream.only_request()), API_KEY);

    let foreign = Upstream::routed(vec![route(
        "GET",
        &agent_path(&id),
        Reply::json(200, &json!({"id": "litellm-other"})),
    )])
    .await;
    let error = get(&Target::gemini(&foreign.base()), &id)
        .await
        .unwrap_err();
    assert_eq!(class_and_sent(&error), (UpstreamErrorClass::Server, true));
}

#[tokio::test]
async fn agent_reference_outside_the_id_alphabet_is_refused_unsent() {
    let upstream = Upstream::routed(Vec::new()).await;
    let target = Target::gemini(&upstream.base());
    for id in ["../files", "Agent", "", &"a".repeat(64)] {
        let error = get(&target, id).await.unwrap_err();
        assert_eq!(
            class_and_sent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{id:?}"
        );
        let error = delete(&target, id).await.unwrap_err();
        assert_eq!(
            class_and_sent(&error),
            (UpstreamErrorClass::BadRequest, false),
            "{id:?}"
        );
    }
    assert_eq!(upstream.requests(), 0);
}

#[tokio::test]
async fn agent_delete_is_deleted_on_success_and_already_gone_on_404() {
    let id = gateway_id();
    let upstream = Upstream::routed(vec![route(
        "DELETE",
        &agent_path(&id),
        Reply::json(200, &json!({})),
    )])
    .await;
    assert_eq!(
        delete(&Target::gemini(&upstream.base()), &id)
            .await
            .unwrap(),
        DeleteOutcome::Deleted
    );
    let sent = upstream.only_request();
    assert_eq!(
        (sent.method.as_str(), sent.path.as_str()),
        ("DELETE", agent_path(&id).as_str())
    );

    let gone = Upstream::routed(Vec::new()).await;
    assert_eq!(
        delete(&Target::gemini(&gone.base()), &id).await.unwrap(),
        DeleteOutcome::AlreadyGone
    );
}

#[tokio::test]
async fn agent_versions_keep_the_version_drop_the_upstream_name_and_pass_the_paging() {
    let id = gateway_id();
    let upstream = Upstream::routed(vec![route(
        "GET",
        &format!("{}/versions", agent_path(&id)),
        Reply::json(
            200,
            &json!({"agentVersions": [
                        {"name": format!("agents/{id}/versions/v1"), "agent": id,
                         "createTime": "2026-12-05T00:00:00Z"},
                        {"name": format!("agents/{id}/versions/v2")}],
                    "nextPageToken": "Cg-tok_2="}),
        ),
    )])
    .await;
    let page = VersionsPage {
        page_size: Some(5),
        page_token: Some("abc".to_owned()),
    };
    let listed = versions(&Target::gemini(&upstream.base()), &id, &page)
        .await
        .unwrap();
    let sent = upstream.only_request();
    assert_eq!(sent.query.as_deref(), Some("pageSize=5&pageToken=abc"));
    assert_eq!(key_of(&sent), API_KEY);
    assert_eq!(
        serde_json::to_value(&listed).unwrap(),
        json!({"agent_versions": [
                   {"version": "v1", "createTime": "2026-12-05T00:00:00Z"},
                   {"version": "v2"}],
               "next_page_token": "Cg-tok_2="})
    );
}

#[tokio::test]
async fn agent_versions_naming_another_agent_or_an_unsafe_next_token_are_malformed() {
    let id = gateway_id();
    let path = format!("{}/versions", agent_path(&id));
    for answer in [
        json!({"agentVersions": [{"name": "agents/litellm-other/versions/v1"}]}),
        json!({"agentVersions": [{"name": format!("agents/{id}/versions/v1"),
                                  "agent": "litellm-other"}]}),
        json!({"agentVersions": [{"name": format!("agents/{id}/versions/../x")}]}),
        json!({"agentVersions": [{"createTime": "2026-12-05T00:00:00Z"}]}),
        json!({"agentVersions": [], "nextPageToken": "a/b"}),
    ] {
        let upstream = Upstream::routed(vec![route("GET", &path, Reply::json(200, &answer))]).await;
        let error = versions(
            &Target::gemini(&upstream.base()),
            &id,
            &VersionsPage::default(),
        )
        .await
        .unwrap_err();
        assert_eq!(
            class_and_sent(&error),
            (UpstreamErrorClass::Server, true),
            "{answer}"
        );
    }
}

// ---- Against the real Gemini API (live register section 110, G16) ----
//
// Without `LITELLM_TEST_GEMINI_API_KEY` these cases are skipped and recorded in `skipped.tsv`;
// in `release` mode they fail. They are the real-machine checks of the register: the gateway id
// is the id Gemini answers with, `litellm-<ulid>` passes Gemini's id rule, a version is named
// `agents/{id}/versions/{v}` and its page token stays inside the adapter's alphabet, and a
// second delete reads as already gone. The agents list (`GET /v1beta/agents`) is answered from
// the gateway's own resource rows, so its live part is the create answer the first case checks.

const GEMINI_BASE: &str = "https://generativelanguage.googleapis.com";
const LIVE_KEY: &str = "LITELLM_TEST_GEMINI_API_KEY";
/// A managed-agent call can take longer than the five seconds of the local cases.
const LIVE_TIMEOUT: Duration = Duration::from_secs(60);

struct LiveAgents {
    adapter: GeminiAdapter,
    credentials: ResolvedCredentials,
    target: Target,
}

impl LiveAgents {
    fn open(test: &str) -> Option<LiveAgents> {
        let env = live::require(test, &[LIVE_KEY]).unwrap()?;
        let adapter = GeminiAdapter::new(deps());
        let credentials = adapter
            .credentials_for(&SecretValue::new(env[LIVE_KEY].clone()))
            .unwrap();
        Some(LiveAgents {
            adapter,
            credentials,
            target: Target::gemini(GEMINI_BASE),
        })
    }

    async fn create(&self, body: Value) -> Created<Agent> {
        let (view, span) = (self.target.view(), tracing::Span::none());
        let mut create = call(request(body), &view, &self.credentials, &span);
        create.timeouts.total_non_stream = LIVE_TIMEOUT;
        create.timeouts.ttft = LIVE_TIMEOUT;
        GeminiAgentsProvider::create_on(&self.adapter, create)
            .await
            .unwrap()
    }

    async fn delete(&self, id: &str) -> DeleteOutcome {
        GeminiAgentsProvider::delete_on(
            &self.adapter,
            &self.target.view(),
            &self.credentials,
            &ProviderResourceRef::new(id),
        )
        .await
        .unwrap()
    }
}

fn is_gateway_agent_id(id: &str) -> bool {
    id.strip_prefix("litellm-").is_some_and(|ulid| {
        ulid.len() == 26
            && ulid
                .chars()
                .all(|c| c.is_ascii_digit() || c.is_ascii_lowercase())
    })
}

#[tokio::test]
async fn live_agent_is_created_under_the_gateway_id_read_back_and_a_second_delete_is_already_gone()
{
    let Some(live) = LiveAgents::open(&litellm_test_suite::test_id!()) else {
        return;
    };
    let created = live
        .create(json!({"description": "litellm live check",
                       "system_instruction": "Reply with one word."}))
        .await;
    let id = created.reference.expose().to_owned();
    let read = GeminiAgentsProvider::get_on(
        &live.adapter,
        &live.target.view(),
        &live.credentials,
        &ProviderResourceRef::new(&id),
    )
    .await;
    // The agent is deleted before any assertion, so a failed check leaves nothing behind.
    let deleted = live.delete(&id).await;
    let deleted_again = live.delete(&id).await;
    assert!(
        is_gateway_agent_id(&id),
        "Gemini accepted and answered the gateway id: {id}"
    );
    assert_eq!(created.view.id.as_deref(), Some(id.as_str()));
    assert_eq!(read.unwrap().id.as_deref(), Some(id.as_str()));
    assert_eq!(deleted, DeleteOutcome::Deleted);
    assert_eq!(
        deleted_again,
        DeleteOutcome::AlreadyGone,
        "deleting an agent Gemini no longer has reads as already gone"
    );
}

#[tokio::test]
async fn live_agent_versions_are_named_under_the_agent_and_page_with_a_safe_token() {
    let Some(live) = LiveAgents::open(&litellm_test_suite::test_id!()) else {
        return;
    };
    let created = live
        .create(json!({"description": "litellm live versions check"}))
        .await;
    let id = created.reference.expose().to_owned();
    let page = |token: Option<String>| VersionsPage {
        page_size: Some(1),
        page_token: token,
    };
    let first = GeminiAgentsProvider::versions_on(
        &live.adapter,
        &live.target.view(),
        &live.credentials,
        &ProviderResourceRef::new(&id),
        &page(None),
    )
    .await;
    let following = match first.as_ref().ok().and_then(|f| f.next_page_token.clone()) {
        Some(next) => Some(
            GeminiAgentsProvider::versions_on(
                &live.adapter,
                &live.target.view(),
                &live.credentials,
                &ProviderResourceRef::new(&id),
                &page(Some(next)),
            )
            .await,
        ),
        None => None,
    };
    // The agent is deleted before any assertion, so a failed check leaves nothing behind.
    let outcome = live.delete(&id).await;
    let first = first.unwrap();
    assert!(
        !first.agent_versions.is_empty(),
        "a created agent has at least one version"
    );
    assert!(
        first
            .agent_versions
            .iter()
            .all(|version| !version.version.is_empty() && !version.version.contains('/')),
        "every version is the last segment of agents/{id}/versions/{{v}}: {first:?}"
    );
    if let Some(following) = following {
        following.expect("Gemini's next page token is accepted back");
    }
    assert_eq!(outcome, DeleteOutcome::Deleted);
}

#[tokio::test]
async fn agent_versions_with_an_unsafe_page_token_are_refused_unsent() {
    let upstream = Upstream::routed(Vec::new()).await;
    let page = VersionsPage {
        page_size: None,
        page_token: Some("a&key=x".to_owned()),
    };
    let error = versions(&Target::gemini(&upstream.base()), &gateway_id(), &page)
        .await
        .unwrap_err();
    assert_eq!(
        class_and_sent(&error),
        (UpstreamErrorClass::BadRequest, false)
    );
    assert_eq!(upstream.requests(), 0);
}
