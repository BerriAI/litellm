//! The search port (plan P5 Task 17): the registry's one-adapter-per-entry rule covers it, a
//! joined adapter keeps it, and a typed stub answers through it.

use std::sync::Arc;
use std::time::{Duration, Instant};

use litellm_domain::money::Quantity;
use litellm_domain::router::Timeouts;
use litellm_domain::usage::{ServiceUnit, Usage};
use litellm_ports::provider::{
    Call, ClientHeaders, FamilyPorts, ProviderId, ProviderPorts, ProviderRegistry, RegistryError,
    ResolvedCredentials,
};
use litellm_ports::search::SearchProvider;
use litellm_protocol::search;
use litellm_test_suite::stubs::{StubBound, StubRefusing, StubSearch};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::app::p4_ports::Target;

fn id(name: &str) -> ProviderId {
    ProviderId(name.to_owned())
}

fn entry(host: &'static str, families: FamilyPorts) -> ProviderPorts {
    ProviderPorts {
        chat: None,
        messages: None,
        responses: None,
        completions: None,
        embeddings: None,
        count_tokens: None,
        models: None,
        families,
        bound: Arc::new(StubBound { id: host }),
    }
}

fn stub(host: &'static str) -> StubSearch {
    let response: search::Response = serde_json::from_value(json!({
        "id": "s-1",
        "results": [{"title": "t", "url": "https://example.com/a"}],
    }))
    .unwrap();
    let mut usage = Usage::default();
    usage.service.insert(
        ServiceUnit::SearchQueries { tier: None },
        Quantity::from_u64(2),
    );
    StubSearch {
        id: host,
        response,
        usage,
    }
}

#[test]
fn registry_rejects_mixed_ports_including_search() {
    let mixed = FamilyPorts {
        search: Some(Arc::new(StubRefusing { id: "intruder" })),
        ..FamilyPorts::default()
    };
    assert_eq!(
        ProviderRegistry::new([entry("host", mixed)]).err(),
        Some(RegistryError::MixedPorts {
            expected: id("host"),
            found: id("intruder"),
        })
    );
    let own = FamilyPorts {
        search: Some(Arc::new(StubRefusing { id: "host" })),
        ..FamilyPorts::default()
    };
    assert!(ProviderRegistry::new([entry("host", own)]).is_ok());
}

#[test]
fn a_search_port_survives_joining_adapters() {
    let joined = entry("host", FamilyPorts::default()).join(entry(
        "host",
        FamilyPorts {
            search: Some(Arc::new(stub("host"))),
            ..FamilyPorts::default()
        },
    ));
    assert!(joined.families.search.is_some());
}

#[tokio::test]
async fn stub_search_provider_implements_the_port() {
    let target = Target::new();
    let view = target.view();
    let creds = ResolvedCredentials::None;
    let span = tracing::Span::none();
    let request: search::Request = serde_json::from_value(json!({"query": ["a", "b"]})).unwrap();
    let port: Arc<dyn SearchProvider> = Arc::new(stub("host"));
    let call = Call {
        request,
        deployment: &view,
        credentials: &creds,
        timeouts: Timeouts::default(),
        request_budget: Instant::now() + Duration::from_secs(60),
        cancel: CancellationToken::new(),
        span: &span,
        attempt_index: 0,
        session_id: None,
        client_headers: ClientHeaders::default(),
    };

    let (response, usage) = port.search(call).await.unwrap();

    assert_eq!(response.id.as_deref(), Some("s-1"));
    assert_eq!(
        usage
            .service
            .get(&ServiceUnit::SearchQueries { tier: None }),
        Some(&Quantity::from_u64(2))
    );
}
