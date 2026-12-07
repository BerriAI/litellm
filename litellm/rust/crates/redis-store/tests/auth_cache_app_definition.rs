//! The auth cache's typed customer app definition on real Redis. The entry literals are the ones
//! `tests/unit/redis/stores/test_auth_cache_app_definition.py` checks against Python's own model,
//! and `auth-store/tests/app_definition.rs` finds after a database read. Change all three together.

mod support;

use litellm_redis_store::auth_cache::{AppDefinitionEntry, AuthObject};
use litellm_redis_testing::Topology;
use rstest::rstest;
use support::auth_cache::round_trip;

#[rstest]
#[case::the_model_defaults(r#"{"resource_type": null, "auto_create_customers_without_app": true}"#)]
#[case::a_type_and_the_flag(
    r#"{"resource_type": "team", "auto_create_customers_without_app": false}"#
)]
#[case::a_key_type(
    r#"{"resource_type": "virtual_key", "auto_create_customers_without_app": true}"#
)]
#[tokio::test]
async fn a_definition_python_wrote_is_read_typed_and_written_back_in_the_same_bytes(
    #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
    #[case] entry: &str,
) {
    let (definition, written) = round_trip::<AppDefinitionEntry>(
        topology,
        AuthObject::CustomerAppDefinition,
        AuthObject::CustomerAppDefinition,
        entry,
    )
    .await;

    assert_eq!(
        (definition.unread, written.as_deref()),
        (Vec::new(), Some(entry))
    );
}
