//! `/v1/messages` served from the response cache a `type: redis` `cache_params` configures, over a
//! real Redis, as `litellm.Cache` caches it: only the call types `supported_call_types` names.

use std::sync::Arc;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use litellm_config::{Config, Environment};
use litellm_gateway::{Admit, AppState, Companion, StoredConfig};
use litellm_redis_testing::{RedisDeployment, Topology};
use rstest::rstest;
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{Mock, MockServer, ResponseTemplate, matchers::method};

const NAMESPACE: &str = "responses";

/// Where `cache_params` says the Redis is: `host` and `port`, or `redis_startup_nodes` for a
/// cluster. Each line is indented to sit under `cache_params`.
fn connection(deployment: &RedisDeployment) -> String {
    match deployment {
        RedisDeployment::Standalone(server) => {
            format!("      host: 127.0.0.1\n      port: {}\n", server.port())
        }
        RedisDeployment::Cluster(cluster) => {
            let nodes: Vec<String> = cluster
                .nodes()
                .map(|(host, port)| format!("{{host: {host}, port: {port}}}"))
                .collect();
            format!("      redis_startup_nodes: [{}]\n", nodes.join(", "))
        }
    }
}

/// The keys of the answers the Redis holds, on every node, beside the counters the rate limiter keeps
/// in the same Redis.
async fn cached_answers(deployment: &RedisDeployment) -> Vec<String> {
    let replies = match deployment {
        RedisDeployment::Standalone(server) => vec![server.cli(&["KEYS", "*"]).await.unwrap()],
        RedisDeployment::Cluster(cluster) => cluster.cli_outputs(&["KEYS", "*"]).await.unwrap(),
    };
    replies
        .iter()
        .flat_map(|reply| reply.lines())
        .map(str::trim)
        .filter(|key| key.contains(":inference-v2:"))
        .map(str::to_owned)
        .collect()
}

/// A deployment keyed by an API key the wire request carries.
const ANTHROPIC: &str = "      model: anthropic/test-model\n      api_key: test-key\n";
/// A deployment whose requests are signed with AWS credentials when they are sent.
const SIGNED_BEDROCK: &str = "      model: bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0\n      aws_access_key_id: test-access\n      aws_secret_access_key: test-secret\n      aws_region_name: us-west-2\n";
/// [`SIGNED_BEDROCK`] signed as another AWS identity.
const SIGNED_BEDROCK_ELSEWHERE: &str = "      model: bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0\n      aws_access_key_id: other-access\n      aws_secret_access_key: other-secret\n      aws_region_name: us-west-2\n";

/// The same Messages call sent twice to a gateway whose `cache_params` connects as `connection`
/// says and adds `cache_settings`, answering whether the second carried a cache key, and how many
/// calls reached the provider.
async fn sent_twice(connection: &str, cache_settings: &str) -> (bool, u64) {
    sent_twice_to([ANTHROPIC; 2], connection, cache_settings, [None, None]).await
}

/// [`sent_twice`], each call to its own model group served by the deployment whose
/// `litellm_params` `deployments` names, and sending the `Cache-Control` header `cache_control`
/// names for it.
async fn sent_twice_to(
    deployments: [&str; 2],
    connection: &str,
    cache_settings: &str,
    cache_control: [Option<&str>; 2],
) -> (bool, u64) {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "test-model",
            "content": [{"type": "text", "text": "hello"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .mount(&upstream)
        .await;
    let model_list: String = deployments
        .iter()
        .enumerate()
        .map(|(group, litellm_params)| {
            format!(
                "  - model_name: public/model-{group}\n    litellm_params:\n{litellm_params}      api_base: \"{}\"\n",
                upstream.uri()
            )
        })
        .collect();
    let config = Config::from_yaml(&format!(
        "model_list:\n{model_list}general_settings:\n  master_key: sk-master\nlitellm_settings:\n  cache: true\n  cache_params:\n      type: redis\n      namespace: {NAMESPACE}\n      ttl: 600\n{connection}{cache_settings}"
    ))
    .unwrap();
    let state = AppState::build(&config, &Environment::default())
        .await
        .unwrap();
    let admit = Arc::new(Admit::new(
        &config,
        &state,
        StoredConfig::Unused(Some(litellm_repositories::StoredObjects::default())),
        Companion::Python,
    ));
    let app = litellm_gateway::router(state, &config);
    let mut answers = Vec::new();
    for (group, cache_control) in cache_control.into_iter().enumerate() {
        let body = json!({"model": format!("public/model-{group}"), "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]});
        let request = cache_control
            .into_iter()
            .fold(Request::post("/v1/messages"), |request, value| {
                request.header("cache-control", value)
            })
            .header("authorization", "Bearer sk-master")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let admitted = admit
            .clone()
            .admit(request)
            .await
            .unwrap_or_else(|_| panic!("the request should be admitted"));
        let response = app.clone().oneshot(admitted).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let cached = response.headers().contains_key("x-litellm-cache-key");
        let answer: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        answers.push((cached, answer));
    }
    assert_eq!(answers[0].1["content"], answers[1].1["content"]);
    let calls = upstream.received_requests().await.unwrap().len();
    (answers[1].0, u64::try_from(calls).unwrap())
}

#[rstest]
#[tokio::test]
async fn the_second_identical_call_is_answered_from_redis_under_the_namespace(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let deployment = RedisDeployment::start(topology).await.unwrap();

    let answered = sent_twice(&connection(&deployment), "").await;

    assert_eq!(answered, (true, 1));
    let keys = cached_answers(&deployment).await;
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert!(keys[0].starts_with(&format!("{NAMESPACE}:")), "{keys:?}");
}

#[rstest]
#[tokio::test]
async fn a_cached_answer_expires_after_the_configured_ttl() {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
    let RedisDeployment::Standalone(server) = &deployment else {
        unreachable!()
    };

    sent_twice(&connection(&deployment), "").await;

    let keys = cached_answers(&deployment).await;
    let ttl: u64 = server
        .cli(&["TTL", &keys[0]])
        .await
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!((595..=600).contains(&ttl), "{ttl}");
}

#[rstest]
#[case::listed("      supported_call_types: [anthropic_messages]\n", true)]
#[case::empty("      supported_call_types: []\n", false)]
#[case::none("      supported_call_types: null\n", false)]
#[case::other_call_types("      supported_call_types: [acompletion, aresponses]\n", false)]
#[case::only_the_async_name("      supported_call_types: [aanthropic_messages]\n", false)]
#[case::excluded("      excluded_call_types: [anthropic_messages]\n", false)]
#[case::opt_in_only("      mode: default_off\n", false)]
#[tokio::test]
async fn messages_are_cached_only_when_the_cache_supports_their_call_type(
    #[case] cache_settings: &str,
    #[case] cached: bool,
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();

    let answered = sent_twice(&connection(&deployment), cache_settings).await;

    let expected = match cached {
        true => (true, 1),
        false => (false, 2),
    };
    assert_eq!(answered, expected);
    let keys = cached_answers(&deployment).await;
    assert_eq!(keys.is_empty(), !cached, "{keys:?}");
}

#[rstest]
#[case::url(false)]
#[case::password(true)]
#[tokio::test]
async fn a_url_a_password_and_max_connections_connect_as_python_does(#[case] password: bool) {
    let server = litellm_redis_testing::RedisServer::start().await.unwrap();
    let connection = match password {
        true => {
            server
                .cli(&["CONFIG", "SET", "requirepass", "cache-secret"])
                .await
                .unwrap();
            format!(
                "      host: 127.0.0.1\n      port: {}\n      password: cache-secret\n      max_connections: 50\n",
                server.port()
            )
        }
        false => format!("      url: {}\n      max_connections: 50\n", server.url()),
    };

    assert_eq!(sent_twice(&connection, "").await, (true, 1));
}

#[rstest]
#[tokio::test]
async fn a_tls_redis_is_reached_with_its_ca() {
    litellm_gateway::install_crypto_provider();
    let server = litellm_redis_testing::RedisTlsServer::start(false)
        .await
        .unwrap();
    let connection = format!(
        "      host: {}\n      port: {}\n      ssl: true\n      ssl_ca_certs: {}\n",
        server.host(),
        server.port(),
        server.files().ca.display()
    );

    assert_eq!(sent_twice(&connection, "").await, (true, 1));
}

#[rstest]
#[case::no_cache_skips_the_lookup([None, Some("no-cache")], (false, 2))]
#[case::no_store_skips_the_write([Some("no-store"), None], (false, 2))]
#[case::directives_are_read_in_any_case([None, Some("max-age=0, No-Cache")], (false, 2))]
#[case::a_directive_with_an_empty_value_is_off([None, Some("no-cache=")], (true, 1))]
#[case::other_directives_are_ignored([Some("max-age=0"), Some("private")], (true, 1))]
#[tokio::test]
async fn the_cache_control_header_opts_a_call_out_as_python_reads_it(
    #[case] cache_control: [Option<&str>; 2],
    #[case] expected: (bool, u64),
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();

    let answered = sent_twice_to([ANTHROPIC; 2], &connection(&deployment), "", cache_control).await;

    assert_eq!(answered, expected);
}

#[rstest]
#[case::the_same_aws_identity([SIGNED_BEDROCK; 2], (true, 1))]
#[case::another_aws_identity([SIGNED_BEDROCK, SIGNED_BEDROCK_ELSEWHERE], (false, 2))]
#[tokio::test]
async fn a_signed_bedrock_call_is_answered_only_from_its_own_aws_identitys_entries(
    #[case] deployments: [&str; 2],
    #[case] expected: (bool, u64),
) {
    let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();

    let answered = sent_twice_to(deployments, &connection(&deployment), "", [None, None]).await;

    assert_eq!(answered, expected);
}
