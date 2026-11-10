use litellm_domain::ids::DeploymentId;
use litellm_domain::managed::placement::{
    binding_allows, catalog_serves, creation_event, required_bindings,
};
use litellm_domain::state::managed_resource::{BindingState, MinBindings, ResourceEvent};
use litellm_domain::usage::detail::EndpointFamily;
use ulid::Ulid;

#[test]
fn min_bindings_default_is_all_placement() {
    assert_eq!(required_bindings(3, MinBindings::All), 3);
    assert_eq!(required_bindings(3, MinBindings::Any), 1);
    assert_eq!(
        creation_event(3, 3, MinBindings::All),
        ResourceEvent::BindingsSatisfied
    );
    assert_eq!(
        creation_event(2, 3, MinBindings::All),
        ResourceEvent::BindingsInsufficient
    );
    assert_eq!(
        creation_event(1, 3, MinBindings::Any),
        ResourceEvent::BindingsSatisfied
    );
    assert_eq!(
        creation_event(0, 3, MinBindings::Any),
        ResourceEvent::BindingsInsufficient
    );
    assert_eq!(
        creation_event(0, 0, MinBindings::All),
        ResourceEvent::BindingsInsufficient
    );
}

#[test]
fn only_an_active_binding_admits_a_deployment() {
    let known = DeploymentId::new(Ulid::new());
    let stranger = DeploymentId::new(Ulid::new());
    for state in [
        BindingState::Creating,
        BindingState::Deleting,
        BindingState::Deleted,
        BindingState::Failed,
    ] {
        assert!(!binding_allows(&[(known, state)], known), "{state:?}");
    }
    assert!(binding_allows(&[(known, BindingState::Active)], known));
    assert!(!binding_allows(&[(known, BindingState::Active)], stranger));
    assert!(!binding_allows(&[], known));
    assert!(binding_allows(
        &[(known, BindingState::Failed), (known, BindingState::Active)],
        known
    ));
}

#[test]
fn catalog_contradiction_excludes_and_silence_does_not() {
    let paths = |p: &[&str]| p.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    assert!(!catalog_serves(
        Some("embedding"),
        &[],
        EndpointFamily::Chat
    ));
    assert!(catalog_serves(Some("chat"), &[], EndpointFamily::Chat));
    assert!(catalog_serves(None, &[], EndpointFamily::Chat));
    assert!(!catalog_serves(
        Some("chat"),
        &paths(&["/v1/embeddings"]),
        EndpointFamily::Chat
    ));
    assert!(catalog_serves(
        None,
        &paths(&["/v1/embeddings", "/v1/chat/completions"]),
        EndpointFamily::Chat
    ));
    assert!(catalog_serves(Some("anything"), &[], EndpointFamily::Files));
}
