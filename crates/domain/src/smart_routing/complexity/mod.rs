//! The complexity router's pure functions (§8.24.3): the heuristic scorers, the trained tier
//! predictor, calibration, the Fuse solver forecast and operator dimensions. No I/O: the
//! classifier calls that may follow live in the application layer.

pub mod breaker;
pub mod cache_cost;
pub mod calibration;
pub mod capability;
pub mod classify;
pub mod compaction;
pub mod custom_dims;
pub mod fuse;
pub mod heuristic_v1;
pub mod keywords;
pub mod oss;
pub mod post;
pub mod rubric;
pub mod soft_floor;
pub mod tier_predictor;

/// One scored dimension: its name, its score and the signal text when it fired.
#[derive(Debug, Clone, PartialEq)]
pub struct DimensionScore {
    pub name: String,
    pub score: f64,
    pub signal: Option<String>,
}

/// Which reference data a decision was made with: the keyword lists, the trained tier artifact
/// (by content hash) and the Fuse preset catalogue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataVersions {
    pub keywords: &'static str,
    pub tier_artifact_sha256: String,
    pub fuse_presets: String,
}

/// The versions of the data embedded in this build.
pub fn embedded_data_versions() -> Result<DataVersions, tier_predictor::ArtifactError> {
    let presets = fuse::presets().map_err(|_| tier_predictor::ArtifactError::Unreadable)?;
    Ok(DataVersions {
        keywords: keywords::KEYWORD_LISTS_REVISION,
        tier_artifact_sha256: tier_predictor::embedded_artifact_sha256(),
        fuse_presets: presets.version.clone(),
    })
}
