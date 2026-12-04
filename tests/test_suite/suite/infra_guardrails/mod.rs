mod alert_filter;
mod cel_rule;
mod cloud_a;
mod cloud_b;
mod cloud_c;
mod content_filter;
mod decision_model;
mod driver_names;
mod envelope;
mod generic_api;
mod legacy_vendors;
mod llm_a;
mod local_a;
mod local_b;
mod policy_cel;
mod reference_vendors_a;
mod saas_s1;
mod saas_s2;
mod saas_s3;
mod saas_s4;
mod saas_s5;
mod saas_s6;
mod saas_s7;
mod semantic_guard;
mod vendor_http;

/// The server's generated composition root, compiled unchanged so the names are tested against
/// what the gateway registers.
#[path = "../../../../crates/server/src/guardrail_registry_gen.rs"]
mod production_registry;
