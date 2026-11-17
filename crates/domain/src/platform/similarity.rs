//! The one cosine similarity and top-k of the gateway (skills, agents, semantic routing and the
//! semantic cache share it, D8). Every result is finite: a vector that is empty, all zero or has a
//! non-finite component has no direction, so there is no similarity to report.

use std::cmp::Ordering;

fn norm(v: &[f32]) -> Option<f64> {
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let squares: f64 = v.iter().map(|x| f64::from(*x) * f64::from(*x)).sum();
    (squares.is_finite() && squares > 0.0).then(|| squares.sqrt())
}

/// `v` scaled to unit length.
pub fn normalize(v: &[f32]) -> Option<Vec<f32>> {
    let norm = norm(v)?;
    Some(v.iter().map(|x| (f64::from(*x) / norm) as f32).collect())
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// The cosine of the angle between `a` and `b`, in `[-1, 1]`.
pub fn cosine(a: &[f32], b: &[f32]) -> Option<f32> {
    if a.len() != b.len() {
        return None;
    }
    let (a, b) = (normalize(a)?, normalize(b)?);
    Some(dot(&a, &b).clamp(-1.0, 1.0) as f32)
}

/// The `k` items most similar to `query`, best first; equal scores order by key. Items that have
/// no similarity to the query are left out.
pub fn top_k<K: Ord + Clone, V: AsRef<[f32]>>(
    query: &[f32],
    items: &[(K, V)],
    k: usize,
) -> Vec<(K, f32)> {
    let Some(query) = normalize(query) else {
        return Vec::new();
    };
    let mut scored: Vec<(K, f32)> = items
        .iter()
        .filter(|(_, vector)| vector.as_ref().len() == query.len())
        .filter_map(|(key, vector)| {
            let vector = normalize(vector.as_ref())?;
            Some((key.clone(), dot(&query, &vector).clamp(-1.0, 1.0) as f32))
        })
        .collect();
    scored.sort_by(|(key_a, score_a), (key_b, score_b)| {
        score_b
            .partial_cmp(score_a)
            .unwrap_or(Ordering::Equal)
            .then_with(|| key_a.cmp(key_b))
    });
    scored.truncate(k);
    scored
}
