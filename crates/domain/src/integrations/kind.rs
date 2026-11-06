//! The destination kinds the gateway ships (§8.19.6). Replaced by the `xtask gen-integrations`
//! output in plan Task 19; until then it lists the kinds with an implementation and the kinds
//! the entitlement gate has to know.

use crate::license::feature::FeatureId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IntegrationKind {
    GenericApi,
    GcsBucket,
    AzureBlob,
    GcsPubsub,
}

persisted_names!(IntegrationKind, id, {
    GenericApi => "generic_api",
    GcsBucket => "gcs_bucket",
    AzureBlob => "azure_blob",
    GcsPubsub => "gcs_pubsub",
});

impl IntegrationKind {
    pub const CONTROLLED: [IntegrationKind; 3] = [
        IntegrationKind::GcsBucket,
        IntegrationKind::AzureBlob,
        IntegrationKind::GcsPubsub,
    ];

    /// The licensed feature a destination of this kind needs; `None` for the core kinds, which
    /// deliver whatever the license state is (§8.17.13).
    pub fn feature_of(self) -> Option<FeatureId> {
        match self {
            IntegrationKind::GenericApi => None,
            IntegrationKind::GcsBucket => Some(FeatureId::CallbackGcsBucket),
            IntegrationKind::AzureBlob => Some(FeatureId::CallbackAzureBlob),
            IntegrationKind::GcsPubsub => Some(FeatureId::CallbackGcsPubsub),
        }
    }
}
