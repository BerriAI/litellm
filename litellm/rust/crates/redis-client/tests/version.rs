mod support;

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use litellm_circuit_breaker::{Breaker, Config, State, Transition};
use litellm_redis_client::{
    CallEvent, Credentials, Error, Feature, Namespace, Operation, RedisClient, RedisConfig,
    RedisEvents, Timeouts,
};
use litellm_redis_testing::{RedisDeployment, Topology, eventually};
use litellm_secret_value::SecretValue;
use rstest::rstest;
use support::{endpoint, reported_versions};

async fn version(client: &RedisClient) -> Result<Option<String>, Error> {
    Ok(client.server_version().await?.map(ToString::to_string))
}

async fn version_at_startup(client: &RedisClient) -> Result<Option<String>, Error> {
    Ok(client
        .server_version_at_startup()
        .await?
        .map(ToString::to_string))
}

#[derive(Default)]
struct Recorded(Mutex<Vec<CallEvent>>);

impl Recorded {
    fn operations(&self) -> Vec<Operation> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .map(|event| event.operation)
            .collect()
    }
}

impl RedisEvents for Recorded {
    fn call(&self, event: &CallEvent) {
        self.0.lock().unwrap().push(*event);
    }

    fn breaker(&self, _transition: &Transition<State>) {}
}

fn breaker() -> Breaker {
    Breaker::new(
        Config {
            failure_threshold: 1,
            recovery_timeout: Duration::from_secs(60),
            timeout_min_duration: Duration::ZERO,
        },
        Box::new(|_| {}),
    )
}

fn connect(
    deployment: &RedisDeployment,
    credentials: Credentials,
    breaker: Option<Breaker>,
    events: &Arc<Recorded>,
) -> RedisClient {
    RedisClient::new(RedisConfig {
        target: endpoint(deployment),
        credentials,
        namespace: Namespace::default(),
        timeouts: Timeouts::new(Duration::from_millis(500), None),
        breaker,
        events: Some(events.clone()),
        health_check: None,
        keepalive: true,
    })
    .unwrap()
}

#[rstest]
#[tokio::test]
async fn the_version_is_the_one_the_server_reports_and_is_asked_for_once(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    let events = Arc::new(Recorded::default());
    let client = connect(&server, Credentials::NONE, None, &events);

    let first = version(&client).await.unwrap();
    let again = version(&client.clone()).await.unwrap();

    let reported = reported_versions(&server).await;
    assert!(first.is_some());
    assert_eq!(first.as_ref(), reported.first());
    assert_eq!(again, first);
    assert_eq!(events.operations(), vec![Operation::Command("INFO")]);
}

#[rstest]
#[tokio::test]
async fn a_startup_read_answers_later_calls_without_reaching_the_events(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    let events = Arc::new(Recorded::default());
    let client = connect(&server, Credentials::NONE, None, &events);

    let at_startup = version_at_startup(&client).await.unwrap();
    let later = version(&client).await.unwrap();

    assert!(at_startup.is_some());
    assert_eq!(
        at_startup.as_ref(),
        reported_versions(&server).await.first()
    );
    assert_eq!(later, at_startup);
    assert_eq!(events.operations(), Vec::new());
}

#[rstest]
#[tokio::test]
async fn a_startup_read_asks_over_a_connection_of_its_own_that_it_closes(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    let client = connect(
        &server,
        Credentials::NONE,
        None,
        &Arc::new(Recorded::default()),
    );

    let at_startup = version_at_startup(&client).await.unwrap();

    assert!(at_startup.is_some());
    eventually(async || {
        let last = server.last_commands().await.unwrap();
        (!last.iter().any(|command| command == "info")).then_some(())
    })
    .await;
}

#[rstest]
#[tokio::test]
async fn a_version_that_could_not_be_asked_for_is_asked_for_again(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    let reported = reported_versions(&server).await;
    server.stop().await.unwrap();
    let client = connect(
        &server,
        Credentials::NONE,
        None,
        &Arc::new(Recorded::default()),
    );

    let while_down = version(&client).await;
    server.resume().await.unwrap();

    assert!(
        matches!(while_down, Err(Error::Transport(_))),
        "{while_down:?}"
    );
    let recovered = eventually(async || version(&client).await.ok()).await;
    assert!(recovered.is_some());
    assert_eq!(recovered.as_ref(), reported.first());
}

#[rstest]
#[tokio::test]
async fn a_failed_startup_read_leaves_the_breaker_and_the_events_alone(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    server.stop().await.unwrap();
    let events = Arc::new(Recorded::default());
    let breaker = breaker();
    let client = connect(&server, Credentials::NONE, Some(breaker.clone()), &events);

    let at_startup = version_at_startup(&client).await;

    assert!(
        matches!(at_startup, Err(Error::Transport(_))),
        "{at_startup:?}"
    );
    assert!(matches!(breaker.state(), State::Closed { hard: 0, .. }));
    assert_eq!(events.operations(), Vec::new());

    let guarded = version(&client).await;

    assert!(matches!(guarded, Err(Error::Transport(_))), "{guarded:?}");
    assert!(matches!(breaker.state(), State::Open { .. }));
}

#[rstest]
#[tokio::test]
async fn a_server_that_refuses_info_has_no_version_from_then_on(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
) {
    let server = RedisDeployment::start(topology).await.unwrap();
    server
        .cli_on_every_node(&[
            "ACL", "SETUSER", "quiet", "on", ">word", "~*", "&*", "+@all", "-info",
        ])
        .await
        .unwrap();
    let events = Arc::new(Recorded::default());
    let client = connect(
        &server,
        Credentials::Static {
            username: Some(SecretValue::new("quiet")),
            password: Some(SecretValue::new("word")),
        },
        None,
        &events,
    );

    let refused = version(&client).await.unwrap();
    server
        .cli_on_every_node(&["ACL", "SETUSER", "quiet", "+info"])
        .await
        .unwrap();
    let allowed_since = version(&client).await.unwrap();

    assert_eq!(refused, None);
    assert_eq!(allowed_since, None);
    assert!(client.supports(Feature::CountedListPop).await.unwrap());
    assert_eq!(events.operations(), vec![Operation::Command("INFO")]);
}
