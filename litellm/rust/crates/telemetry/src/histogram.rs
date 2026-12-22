//! Fixed-bucket counts, so a report carries a distribution and never a single request's value.

use serde::Serialize;

pub const LATENCY_BOUNDS_MS: &[f64] = &[
    50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0, 60000.0, 120000.0,
];
pub const BLOCK_COUNT_BOUNDS: &[f64] = &[1.0, 5.0, 20.0, 100.0];
pub const ATTEMPT_BOUNDS: &[f64] = &[0.0, 1.0, 2.0, 3.0];

/// `counts[i]` holds the values `<= bounds[i]`, the last slot everything above. Negative, NaN and
/// infinite values are counted in `invalid` instead of a bucket.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Histogram {
    #[serde(skip)]
    bounds: &'static [f64],
    counts: Vec<u64>,
    invalid: u64,
}

impl Histogram {
    pub fn empty(bounds: &'static [f64]) -> Self {
        Self {
            bounds,
            counts: vec![0; bounds.len() + 1],
            invalid: 0,
        }
    }

    pub fn add(&mut self, value: Option<f64>) {
        let Some(value) = value else {
            return;
        };
        if !value.is_finite() || value < 0.0 {
            self.invalid += 1;
            return;
        }
        self.counts[self.bounds.partition_point(|bound| *bound < value)] += 1;
    }

    pub fn merge(&mut self, other: &Self) {
        self.counts
            .iter_mut()
            .zip(&other.counts)
            .for_each(|(count, more)| *count += more);
        self.invalid += other.invalid;
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::on_a_bound(Some(50.0), json!({"counts": [1, 0, 0], "invalid": 0}))]
    #[case::between(Some(50.5), json!({"counts": [0, 1, 0], "invalid": 0}))]
    #[case::above_all(Some(101.0), json!({"counts": [0, 0, 1], "invalid": 0}))]
    #[case::negative(Some(-1.0), json!({"counts": [0, 0, 0], "invalid": 1}))]
    #[case::nan(Some(f64::NAN), json!({"counts": [0, 0, 0], "invalid": 1}))]
    #[case::infinite(Some(f64::INFINITY), json!({"counts": [0, 0, 0], "invalid": 1}))]
    #[case::missing(None, json!({"counts": [0, 0, 0], "invalid": 0}))]
    fn a_value_lands_in_the_first_bucket_bounding_it(
        #[case] value: Option<f64>,
        #[case] expected: serde_json::Value,
    ) {
        let mut histogram = Histogram::empty(&[50.0, 100.0]);
        histogram.add(value);
        assert_eq!(serde_json::to_value(&histogram).unwrap(), expected);
    }

    #[rstest]
    fn merging_adds_every_bucket_and_the_invalid_count() {
        let mut first = Histogram::empty(&[50.0]);
        first.add(Some(10.0));
        first.add(Some(-1.0));
        let mut second = Histogram::empty(&[50.0]);
        second.add(Some(10.0));
        second.add(Some(60.0));
        first.merge(&second);
        assert_eq!(
            serde_json::to_value(&first).unwrap(),
            json!({"counts": [2, 1], "invalid": 1})
        );
    }
}
