//! Okapi BM25 over the messages of one request (design §8.23.10, the reference scorer of
//! `litellm/compression/scoring/bm25.py`): no stemmer, only a prefix expansion, so `auth` finds
//! `authentication`. The parameters are the reference defaults.

use std::collections::{BTreeMap, BTreeSet};

/// Term frequency saturation of the reference scorer.
pub const K1: f64 = 1.5;
/// Length normalisation of the reference scorer.
pub const B: f64 = 0.75;
/// A query term shorter than this only matches a document token that is exactly the term.
const MIN_PREFIX_CHARS: usize = 4;

/// Lowercase tokens made of `a-z`, `0-9` and `_`.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn expanded_tf(term: &str, counts: &BTreeMap<&str, u64>) -> u64 {
    if let Some(exact) = counts.get(term) {
        return *exact;
    }
    if term.chars().count() < MIN_PREFIX_CHARS {
        return 0;
    }
    counts
        .iter()
        .filter(|(token, _)| **token != term && token.starts_with(term))
        .map(|(_, count)| *count)
        .sum::<u64>()
}

/// One score per document, higher is more relevant. A query without terms, or no document, scores
/// zero everywhere.
pub fn score(query: &str, docs: &[String], k1: f64, b: f64) -> Vec<f64> {
    let terms = tokenize(query);
    if terms.is_empty() || docs.is_empty() {
        return vec![0.0; docs.len()];
    }
    let tokens: Vec<Vec<String>> = docs.iter().map(|doc| tokenize(doc)).collect();
    let n = tokens.len() as f64;
    let avgdl = tokens.iter().map(|t| t.len() as f64).sum::<f64>() / n;
    let mut df: BTreeMap<&str, u64> = BTreeMap::new();
    for doc in &tokens {
        let seen: BTreeSet<&str> = doc.iter().map(String::as_str).collect();
        for term in seen {
            *df.entry(term).or_insert(0) += 1;
        }
    }
    let idf: BTreeMap<&str, f64> = terms
        .iter()
        .map(String::as_str)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|term| {
            let with_term = df.get(term).copied().unwrap_or(0) as f64;
            (term, ((n - with_term + 0.5) / (with_term + 0.5) + 1.0).ln())
        })
        .collect();
    tokens
        .iter()
        .map(|doc| {
            if doc.is_empty() {
                return 0.0;
            }
            let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
            for token in doc {
                *counts.entry(token.as_str()).or_insert(0) += 1;
            }
            let dl = doc.len() as f64;
            terms
                .iter()
                .filter_map(|term| {
                    let tf = expanded_tf(term, &counts);
                    if tf == 0 {
                        return None;
                    }
                    let tf = tf as f64;
                    let weight = idf.get(term.as_str())?;
                    Some(weight * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl)))
                })
                .sum::<f64>()
        })
        .collect()
}
