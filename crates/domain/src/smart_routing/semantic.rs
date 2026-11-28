//! The semantic router's decision (§8.24.2): cosine similarity of the query against the
//! utterance vectors of each route, the global top `k`, a mean per route, the best route when its
//! score reaches its threshold.

use std::collections::BTreeMap;

use super::decision::Cause;
use crate::platform::similarity::{normalize, top_k};

pub const DEFAULT_TOP_K: usize = 5;
pub const DEFAULT_SCORE_THRESHOLD: f32 = 0.3;

#[derive(Debug, Clone, PartialEq)]
pub struct RouteVectors {
    pub name: String,
    pub vectors: Vec<Vec<f32>>,
    pub score_threshold: Option<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision {
    pub target: String,
    pub cause: Cause,
    pub score: Option<f32>,
}

impl Decision {
    fn default_with(default: &str, cause: Cause) -> Decision {
        Decision {
            target: default.to_owned(),
            cause,
            score: None,
        }
    }
}

/// `query` and every utterance vector are scaled to unit length before the cosine, so only
/// direction counts. A query with no direction, or vectors that cannot be compared with it at all,
/// is a `SemanticError` and routes to `default`.
pub fn decide(query: &[f32], routes: &[RouteVectors], default: &str, k: usize) -> Decision {
    if normalize(query).is_none() {
        return Decision::default_with(default, Cause::SemanticError);
    }
    let items: Vec<((&str, usize), &[f32])> = routes
        .iter()
        .flat_map(|route| {
            route
                .vectors
                .iter()
                .enumerate()
                .map(|(index, vector)| ((route.name.as_str(), index), vector.as_slice()))
        })
        .collect();
    if items.is_empty() {
        return Decision::default_with(default, Cause::SemanticNoMatch);
    }
    let ranked = top_k(query, &items, k);
    if ranked.is_empty() {
        return Decision::default_with(default, Cause::SemanticError);
    }
    let mut sums: BTreeMap<&str, (f64, usize)> = BTreeMap::new();
    for ((name, _), score) in &ranked {
        let entry = sums.entry(name).or_default();
        entry.0 += f64::from(*score);
        entry.1 += 1;
    }
    let mut best: Option<(&str, f32)> = None;
    for (name, (sum, count)) in sums {
        let score = (sum / count as f64) as f32;
        if best.is_none_or(|(_, top)| score > top) {
            best = Some((name, score));
        }
    }
    let Some((name, score)) = best else {
        return Decision::default_with(default, Cause::SemanticNoMatch);
    };
    let threshold = routes
        .iter()
        .find(|route| route.name == name)
        .and_then(|route| route.score_threshold)
        .unwrap_or(DEFAULT_SCORE_THRESHOLD);
    if score >= threshold {
        Decision {
            target: name.to_owned(),
            cause: Cause::SemanticMatch,
            score: Some(score),
        }
    } else {
        Decision {
            target: default.to_owned(),
            cause: Cause::SemanticNoMatch,
            score: Some(score),
        }
    }
}
