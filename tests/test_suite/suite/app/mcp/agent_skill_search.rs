//! The agent search and skill search virtual tools (design §8.10.11) over fake catalog, invoker and
//! registry ports: when they are listed, who they answer, what a hit carries, and that nothing
//! about them opens a way around the call pipeline.
//!
//! D2 exception: the registries are typed stand-ins that return the entries of the organization
//! of the principal they are asked for, as `AgentService::listing` and `SkillService::search`
//! (which the real tools call, with the principal of the MCP session) do; those two functions are
//! covered over the real repositories by `app::platform::skills` and the agent suites.

use std::sync::{Arc, Mutex, PoisonError};

use futures_util::future::BoxFuture;
use litellm_app::mcp::McpPrincipal;
use litellm_app::mcp::catalog::CatalogTool;
use litellm_app::mcp::features::{
    AGENT_SEARCH_TOOL, CALL_TOOL, FeatureError, ProxyIds, RegistryHit, RegistrySearch,
    RegistrySearchError, SEARCH_TOOL, SKILL_SEARCH_TOOL, ToolCatalog, ToolSearch, VirtualCall,
};
use litellm_domain::ids::OrgId;
use litellm_domain::mcp::permission::TriState;
use litellm_domain::mcp::session::RouteScope;
use serde_json::{Map, Value, json};
use tokio_util::sync::CancellationToken;
use ulid::Ulid;
use zeroize::Zeroizing;

use super::features::mcp_principal;

struct Catalog;

impl ToolCatalog for Catalog {
    fn all_tools<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
    ) -> BoxFuture<'a, Result<Vec<CatalogTool>, FeatureError>> {
        Box::pin(async move { Ok(Vec::new()) })
    }
}

#[derive(Default)]
struct Invoker(Mutex<u32>);

impl litellm_app::mcp::features::ToolInvoker for Invoker {
    fn invoke<'a>(
        &'a self,
        _principal: &'a McpPrincipal,
        _scope: &'a RouteScope,
        _request: litellm_app::mcp::call::ToolCallRequest,
        _cancel: CancellationToken,
    ) -> BoxFuture<
        'a,
        Result<litellm_app::mcp::call::ToolCallOutcome, litellm_app::mcp::call::McpCallError>,
    > {
        Box::pin(async move {
            *self.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;
            Err(litellm_app::mcp::call::McpCallError::UnknownTool)
        })
    }
}

/// Entries by organization; asked as a principal, it answers with that organization's entries.
struct Registry {
    entries: Vec<(OrgId, RegistryHit)>,
    asked_as: Mutex<Vec<(OrgId, String, usize)>>,
}

impl RegistrySearch for Registry {
    fn search<'a>(
        &'a self,
        principal: &'a McpPrincipal,
        query: &'a str,
        top_k: usize,
    ) -> BoxFuture<'a, Result<Vec<RegistryHit>, RegistrySearchError>> {
        Box::pin(async move {
            let org = principal.principal.org;
            self.asked_as
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((org, query.to_owned(), top_k));
            Ok(self
                .entries
                .iter()
                .filter(|(owner, _)| *owner == org)
                .map(|(_, hit)| hit.clone())
                .take(top_k)
                .collect())
        })
    }
}

fn hit(id: &str, name: &str) -> RegistryHit {
    RegistryHit {
        id: id.to_owned(),
        name: name.to_owned(),
        description: Some(format!("{name} does things")),
        score: Some(0.9),
    }
}

fn registry(owner: OrgId, hit: RegistryHit) -> Arc<Registry> {
    Arc::new(Registry {
        entries: vec![(owner, hit)],
        asked_as: Mutex::new(Vec::new()),
    })
}

fn search_over(
    agents: Option<Arc<Registry>>,
    skills: Option<Arc<Registry>>,
) -> (ToolSearch<Catalog, Invoker>, Arc<Invoker>) {
    let invoker = Arc::new(Invoker::default());
    let tool_search = ToolSearch::new(
        Arc::new(Catalog),
        Arc::clone(&invoker),
        Arc::new(ProxyIds::new(vec![Zeroizing::new([7u8; 32])]).unwrap()),
    )
    .with_registries(
        agents.map(|r| r as Arc<dyn RegistrySearch>),
        skills.map(|r| r as Arc<dyn RegistrySearch>),
    );
    (tool_search, invoker)
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn found(result: &Value) -> Vec<Value> {
    serde_json::from_str(result["content"][0]["text"].as_str().unwrap()).unwrap()
}

#[tokio::test]
async fn tools_list_exposes_the_two_tools_only_when_tool_search_is_enabled_for_the_principal() {
    let org = OrgId::new(Ulid::new());
    let (tool_search, _) = search_over(
        Some(registry(org, hit("a1", "agent"))),
        Some(registry(org, hit("s1", "skill"))),
    );
    let on = mcp_principal(TriState::On);
    let listed = tool_search
        .list(&on, &RouteScope::Aggregate, false, &|_| false)
        .await
        .unwrap()
        .unwrap();
    let names: Vec<&str> = listed.iter().map(|t| t["name"].as_str().unwrap()).collect();
    assert!(names.contains(&AGENT_SEARCH_TOOL) && names.contains(&SKILL_SEARCH_TOOL));
    assert!(names.contains(&SEARCH_TOOL) && names.contains(&CALL_TOOL));
    let off = mcp_principal(TriState::Off);
    assert!(
        tool_search
            .list(&off, &RouteScope::Aggregate, true, &|_| true)
            .await
            .unwrap()
            .is_none()
    );
    assert!(
        tool_search
            .registry_search(
                &off,
                true,
                AGENT_SEARCH_TOOL,
                &args(json!({ "query": "x" }))
            )
            .await
            .is_none(),
        "a principal without tool search cannot call the tool either"
    );
}

#[tokio::test]
async fn an_unconfigured_registry_has_no_tool() {
    let (tool_search, _) = search_over(None, None);
    let on = mcp_principal(TriState::On);
    let listed = tool_search
        .list(&on, &RouteScope::Aggregate, false, &|_| false)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(listed.len(), 2);
    assert!(
        tool_search
            .registry_search(
                &on,
                false,
                SKILL_SEARCH_TOOL,
                &args(json!({ "query": "x" }))
            )
            .await
            .is_none()
    );
}

#[tokio::test]
async fn returns_only_agents_and_skills_visible_to_the_caller() {
    let caller = mcp_principal(TriState::On);
    let other_org = OrgId::new(Ulid::new());
    let agents = Arc::new(Registry {
        entries: vec![
            (caller.principal.org, hit("mine", "my agent")),
            (other_org, hit("theirs", "their agent")),
        ],
        asked_as: Mutex::new(Vec::new()),
    });
    let skills = Arc::new(Registry {
        entries: vec![
            (caller.principal.org, hit("litellm_skill_mine", "my skill")),
            (other_org, hit("litellm_skill_theirs", "their skill")),
        ],
        asked_as: Mutex::new(Vec::new()),
    });
    let (tool_search, _) = search_over(Some(agents), Some(skills));
    for (tool, mine) in [
        (AGENT_SEARCH_TOOL, "mine"),
        (SKILL_SEARCH_TOOL, "litellm_skill_mine"),
    ] {
        let result = tool_search
            .registry_search(&caller, false, tool, &args(json!({ "query": "anything" })))
            .await
            .unwrap();
        let hits = found(&result);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0]["id"], mine);
    }
}

#[tokio::test]
async fn mcp_session_of_another_org_never_sees_this_orgs_agents() {
    let owner = mcp_principal(TriState::On);
    let outsider = mcp_principal(TriState::On);
    let (tool_search, _) = search_over(
        Some(registry(owner.principal.org, hit("a1", "private agent"))),
        None,
    );
    let result = tool_search
        .registry_search(
            &outsider,
            false,
            AGENT_SEARCH_TOOL,
            &args(json!({ "query": "private" })),
        )
        .await
        .unwrap();
    assert!(found(&result).is_empty());
}

#[tokio::test]
async fn search_never_returns_skill_content_or_agent_credentials() {
    let caller = mcp_principal(TriState::On);
    let (tool_search, _) = search_over(
        Some(registry(caller.principal.org, hit("a1", "agent"))),
        Some(registry(
            caller.principal.org,
            hit("litellm_skill_1", "skill"),
        )),
    );
    for tool in [AGENT_SEARCH_TOOL, SKILL_SEARCH_TOOL] {
        let result = tool_search
            .registry_search(&caller, false, tool, &args(json!({ "query": "x" })))
            .await
            .unwrap();
        for entry in found(&result) {
            let mut keys: Vec<&str> = entry
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(keys, ["description", "id", "name", "score"]);
        }
    }
}

#[tokio::test]
async fn calling_an_agent_through_mcp_tool_call_goes_through_the_mcp_pipeline_authorization() {
    let caller = mcp_principal(TriState::On);
    let (tool_search, invoker) = search_over(
        Some(registry(caller.principal.org, hit("a1", "agent"))),
        None,
    );
    let outcome = tool_search
        .call(
            &caller,
            &RouteScope::Aggregate,
            &args(json!({ "name": AGENT_SEARCH_TOOL, "arguments": { "query": "x" } })),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(
        matches!(outcome, VirtualCall::UnknownTool),
        "a virtual tool is not a catalog tool, so mcp_tool_call cannot reach it"
    );
    assert_eq!(
        *invoker.0.lock().unwrap(),
        0,
        "nothing reached the pipeline"
    );
}

#[tokio::test]
async fn virtual_tool_arguments_over_the_depth_or_node_limit_are_rejected() {
    let caller = mcp_principal(TriState::On);
    let (tool_search, _) = search_over(
        Some(registry(caller.principal.org, hit("a1", "agent"))),
        None,
    );
    let mut deep = json!("leaf");
    for _ in 0..40 {
        deep = json!({ "next": deep });
    }
    for bad in [
        json!({ "query": "x", "extra": deep }),
        json!({ "query": "x", "extra": vec![0; 20_000] }),
        json!({ "query": "x", "top_k": 1000 }),
        json!({ "top_k": 3 }),
    ] {
        let result = tool_search
            .registry_search(&caller, false, AGENT_SEARCH_TOOL, &args(bad))
            .await
            .unwrap();
        assert_eq!(result["isError"], true);
    }
}

#[tokio::test]
async fn query_embedding_is_billed_to_the_caller_as_a_subcall() {
    let caller = mcp_principal(TriState::On);
    let agents = registry(caller.principal.org, hit("a1", "agent"));
    let (tool_search, _) = search_over(Some(Arc::clone(&agents)), None);
    tool_search
        .registry_search(
            &caller,
            false,
            AGENT_SEARCH_TOOL,
            &args(json!({ "query": "find me", "top_k": 3 })),
        )
        .await
        .unwrap();
    // The registry is asked as the MCP principal itself, the parent of the embedding sub call.
    assert_eq!(
        *agents.asked_as.lock().unwrap(),
        [(caller.principal.org, "find me".to_owned(), 3)]
    );
}
