//! The destination kinds the gateway ships (§8.19.6). Replaced by the `xtask gen-integrations`
//! output in plan Task 19; until then it lists the kinds with an implementation.

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntegrationKind {
    GenericApi,
}

persisted_names!(IntegrationKind, id, {
    GenericApi => "generic_api",
});
