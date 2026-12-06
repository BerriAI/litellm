//! The integration, guardrail, policy, prompt, MCP and vector store pages against a real gateway
//! process (plan P10 Task 42): the vitest suite in `console/src/pages/integrations.test.tsx`.

use serial_test::serial;

use super::pages_common::run_batch;

#[tokio::test(flavor = "multi_thread")]
#[serial(pg_heavy)]
async fn integration_pages_vitest_suite_passes_against_a_real_gateway() {
    run_batch(
        &litellm_test_suite::test_id!(),
        "src/pages/integrations.test.tsx",
        &[
            "logging-and-alerts",
            "guardrails",
            "policies",
            "prompts",
            "mcp-servers",
            "vector-stores",
        ],
        &[
            "pages_integrations::unlicensed_sinks_offer_only_narrow_disable_delete",
            "pages_integrations::destination_and_vendor_secrets_never_render_or_reload",
            "pages_integrations::forms_are_generated_from_the_integration_kinds_schema_and_show_field_paths_on_422",
        ],
    )
    .await;
}
