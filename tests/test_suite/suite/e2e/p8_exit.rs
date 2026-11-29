//! P8 exit cases (plan Task 72). The generated integration and guardrail sources agree with their
//! manifests and the P8 source guards hold. The MCP guardrail path through the gateway process
//! needs the P7 tool call assembly, which the server of this branch does not have, so it is gated
//! by E-LIVE-1 like the P4 cases: without its variable it is skipped and recorded, and with it
//! it fails until written, so a skip is never read as a pass.

use litellm_test_suite::live;
use xtask::repo::workspace_root;

#[test]
fn generated_sources_agree_with_their_manifests() {
    let root = workspace_root().unwrap();
    let stale = xtask::gen_integrations::run(&root, true).unwrap();
    assert!(
        stale.is_empty(),
        "run `xtask gen-integrations`, these differ: {stale:?}"
    );
}

#[test]
fn p8_source_guards_hold() {
    let root = workspace_root().unwrap();
    let violations = xtask::p8_guards::run(&root).unwrap();
    let found: Vec<String> = violations
        .iter()
        .map(|v| format!("{} {}: {}", v.rule, v.path, v.message))
        .collect();
    assert!(found.is_empty(), "{found:?}");
}

const MCP_GUARDRAILS: &str = "e2e::p8_exit::mcp_guardrail_modes_through_the_tool_call_pipeline";

#[tokio::test]
async fn mcp_guardrail_modes_through_the_tool_call_pipeline() {
    let vars = ["LITELLM_TEST_P7_TOOL_CALL_PIPELINE"];
    let Some(env) = live::require(MCP_GUARDRAILS, &vars).unwrap() else {
        return;
    };
    assert!(env.contains_key(vars[0]));
    panic!("{MCP_GUARDRAILS}: the gateway process has no MCP assembly to run it against");
}
