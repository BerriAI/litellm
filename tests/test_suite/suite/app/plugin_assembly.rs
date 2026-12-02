//! The built-in plugins as bindings of the plugin chain (design §8.6, §8.23): a plugin that is on
//! is in the chain, in the fixed order, failing closed; a plugin that is off is not there. The
//! collaborators are the typed stand-ins of the plugin suites.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::plugins::assemble::{
    GatewayPluginParts, InterceptionParts, SkillsParts, gateway_bindings,
};
use litellm_app::plugins::{
    DuringScope, FailureMode, PluginBinding, PluginChain, PluginMode, PreCallEffect,
};
use litellm_domain::ids::{ApiKeyId, OrgId, TeamId};
use litellm_ports::plugin::{CallContextView, PrincipalSummary};
use ulid::Ulid;

use crate::app::platform::compression::{assembly_parts, assembly_request};
use crate::app::platform::skills_injection::assembly_source;
use crate::app::sandbox::code_exec::{Handle, assembly_cache, assembly_loop};

const TIMEOUT: Duration = Duration::from_secs(90);

fn parts(compression: bool, skills: bool, interception: bool) -> GatewayPluginParts<Handle> {
    GatewayPluginParts {
        compression: compression.then(assembly_parts),
        skills: skills.then(|| SkillsParts {
            source: assembly_source(),
            code: assembly_loop(),
            timeout: TIMEOUT,
        }),
        interception: interception.then(|| InterceptionParts {
            code: assembly_loop(),
            cache: assembly_cache(),
            ids: Arc::new(UlidGen),
            timeout: TIMEOUT,
        }),
    }
}

fn ids(bindings: &[PluginBinding]) -> Vec<String> {
    bindings
        .iter()
        .map(|binding| binding.plugin.id().to_owned())
        .collect()
}

#[test]
fn a_plugin_that_is_off_has_no_binding() {
    let bindings = gateway_bindings(parts(false, false, false));
    assert!(bindings.is_empty());
    assert!(PluginChain::new(bindings, false).unwrap().is_empty());
}

#[test]
fn each_plugin_that_is_on_is_in_the_chain_alone() {
    for (flags, expected) in [
        ((true, false, false), "compression_interception"),
        ((false, true, false), "litellm_skills"),
        ((false, false, true), "code_interpreter_interception"),
    ] {
        let bindings = gateway_bindings(parts(flags.0, flags.1, flags.2));
        assert_eq!(ids(&bindings), [expected]);
        assert!(!PluginChain::new(bindings, false).unwrap().is_empty());
    }
}

#[test]
fn plugins_that_are_on_come_in_a_fixed_order_and_fail_closed() {
    let bindings = gateway_bindings(parts(true, true, true));
    assert_eq!(
        ids(&bindings),
        [
            "compression_interception",
            "litellm_skills",
            "code_interpreter_interception"
        ]
    );
    for binding in &bindings {
        assert_eq!(binding.failure_mode, FailureMode::FailClosed);
        assert_eq!(binding.mode, PluginMode::Blocking);
        assert_eq!(binding.during, DuringScope::PerAttempt);
        assert!(!binding.requires_full_response);
    }
    assert_eq!(bindings[1].timeout, TIMEOUT);
}

#[tokio::test]
async fn the_compression_plugin_acts_through_the_chain() {
    let bindings = gateway_bindings(parts(true, false, false));
    let chain = PluginChain::new(bindings, false).unwrap();
    let mut view = CallContextView {
        principal: PrincipalSummary {
            key_id: ApiKeyId::new(Ulid::new()),
            team_id: Some(TeamId::new(Ulid::new())),
            org_id: Some(OrgId::new(Ulid::new())),
        },
        group: "claude".to_owned(),
        model: "claude".to_owned(),
        tags: Vec::new(),
        request: assembly_request(),
    };
    let before = view.request.clone();
    let effect = chain.pre_call(&mut view).await.unwrap();
    assert_eq!(effect, PreCallEffect::RequestModified);
    assert_ne!(view.request, before);
}

fn scoped_view(principal: &litellm_app::auth::Principal) -> CallContextView {
    CallContextView {
        principal: PrincipalSummary {
            key_id: principal.key.unwrap_or_else(|| ApiKeyId::new(Ulid::nil())),
            team_id: Some(principal.team),
            org_id: Some(principal.org),
        },
        group: "claude".to_owned(),
        model: "claude".to_owned(),
        tags: Vec::new(),
        request: serde_json::json!({}),
    }
}

#[tokio::test]
async fn what_compression_saved_is_noted_on_the_scope_of_its_own_call_only() {
    use litellm_app::inference::CallScope;
    use litellm_app::platform::compression::SavingsSink;
    use litellm_app::plugins::runtime::ControlsSavings;
    use litellm_domain::ids::RequestId;
    use litellm_domain::mcp::permission::TriState;
    use tokio_util::sync::CancellationToken;

    let mine = crate::app::mcp::features::mcp_principal(TriState::On).principal;
    let other = crate::app::mcp::features::mcp_principal(TriState::On).principal;
    let scope = CallScope::new(
        Arc::clone(&mine),
        RequestId::from_ulid(Ulid::new()),
        CancellationToken::new(),
    );
    let (own, foreign) = (scoped_view(&mine), scoped_view(&other));
    scope
        .run(async {
            ControlsSavings.record(&own, "call", 42);
            ControlsSavings.record(&foreign, "call", 7);
        })
        .await;
    ControlsSavings.record(&own, "call", 9);
    assert_eq!(
        scope.take_controls(),
        [serde_json::json!({ "control": "compression", "saved_tokens": 42 })]
    );
    assert!(scope.take_controls().is_empty());
    assert!(
        CallScope::current().is_none(),
        "outside a hook there is no scope"
    );
}

#[tokio::test]
async fn the_caller_resolves_only_inside_the_hook_of_its_own_call() {
    use litellm_app::inference::CallScope;
    use litellm_app::platform::skills::CallerResolver;
    use litellm_app::plugins::runtime::ScopedCaller;
    use litellm_domain::ids::RequestId;
    use litellm_domain::mcp::permission::TriState;
    use tokio_util::sync::CancellationToken;

    let mine = crate::app::mcp::features::mcp_principal(TriState::On).principal;
    let other = crate::app::mcp::features::mcp_principal(TriState::On).principal;
    let scope = CallScope::new(
        Arc::clone(&mine),
        RequestId::from_ulid(Ulid::new()),
        CancellationToken::new(),
    );
    let (own, foreign) = (scoped_view(&mine), scoped_view(&other));
    assert!(ScopedCaller.resolve(&own.principal).await.is_none());
    scope
        .run(async {
            let found = ScopedCaller.resolve(&own.principal).await.unwrap();
            assert_eq!(found.team, mine.team);
            assert!(ScopedCaller.resolve(&foreign.principal).await.is_none());
        })
        .await;
}
