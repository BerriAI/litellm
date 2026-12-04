//! Probability calibration (§8.24.3): a logistic mapping fitted offline, applied as
//! `sigmoid(slope * logit(clip(p)) + intercept)`.

/// Probabilities are clipped this far from 0 and 1 before the logit so the logit is finite.
pub const CLIP: f64 = 1e-6;

pub fn sigmoid(probability: f64, slope: f64, intercept: f64) -> f64 {
    let clipped = probability.clamp(CLIP, 1.0 - CLIP);
    let logit = slope * (clipped / (1.0 - clipped)).ln() + intercept;
    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let exponential = logit.exp();
        exponential / (1.0 + exponential)
    }
}
