//! When a held credential is fresh, due for a refresh, or no longer usable. Pure: the clock is
//! an argument.

use std::time::{Duration, SystemTime};

/// Where a held credential stands against the clock. "Should it be refreshed" and "can it be
/// used" are separate answers, and `Stale` is the state where both are yes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Standing {
    /// Usable, and no refresh is due.
    Fresh,
    /// Usable, and a refresh is due.
    Stale,
    /// Not usable.
    Expired,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Window {
    BeforeExpiry(Duration),
    FractionOfLifetime { numerator: u32, denominator: u32 },
}

const DEFAULT_RECHECK: Duration = Duration::from_secs(5);

/// A provider's refresh timing, declared as a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    window: Window,
    recheck: Duration,
    undated_hold: Option<Duration>,
}

impl Policy {
    const fn new(window: Window) -> Self {
        Self {
            window,
            recheck: DEFAULT_RECHECK,
            undated_hold: None,
        }
    }

    /// A refresh is due from `window` before the expiry.
    pub const fn before_expiry(window: Duration) -> Self {
        Self::new(Window::BeforeExpiry(window))
    }

    /// A refresh is due only once the credential has expired, so it is never `Stale`.
    pub const fn at_expiry() -> Self {
        Self::before_expiry(Duration::ZERO)
    }

    /// A refresh is due once `numerator / denominator` of the lifetime has passed.
    pub const fn fraction_of_lifetime(numerator: u32, denominator: u32) -> Self {
        assert!(denominator > 0 && numerator <= denominator);
        Self::new(Window::FractionOfLifetime {
            numerator,
            denominator,
        })
    }

    /// The least time between two refresh attempts while the held credential stays `Stale`.
    pub const fn recheck_every(self, recheck: Duration) -> Self {
        Self { recheck, ..self }
    }

    /// A credential with no expiry is due for a refresh once it has been held for `age`.
    /// Without this it is held for good.
    pub const fn refresh_undated_after(self, age: Duration) -> Self {
        Self {
            undated_hold: Some(age),
            ..self
        }
    }

    pub const fn recheck(&self) -> Duration {
        self.recheck
    }

    /// When a credential obtained at `obtained_at` becomes due for a refresh. `None` is never.
    pub fn refresh_at(
        &self,
        obtained_at: SystemTime,
        expires_at: Option<SystemTime>,
    ) -> Option<SystemTime> {
        let Some(expires_at) = expires_at else {
            return self
                .undated_hold
                .and_then(|age| obtained_at.checked_add(age));
        };
        Some(match self.window {
            Window::BeforeExpiry(window) => expires_at.checked_sub(window).unwrap_or(obtained_at),
            Window::FractionOfLifetime {
                numerator,
                denominator,
            } => {
                let lifetime = expires_at.duration_since(obtained_at).unwrap_or_default();
                let elapsed = lifetime
                    .checked_mul(numerator)
                    .map_or(lifetime, |scaled| scaled / denominator);
                obtained_at + elapsed
            }
        })
    }

    pub fn standing(
        &self,
        obtained_at: SystemTime,
        expires_at: Option<SystemTime>,
        now: SystemTime,
    ) -> Standing {
        if expires_at.is_some_and(|expires_at| expires_at <= now) {
            return Standing::Expired;
        }
        match self.refresh_at(obtained_at, expires_at) {
            Some(refresh_at) if refresh_at <= now => Standing::Stale,
            _ => Standing::Fresh,
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const OBTAINED: Duration = Duration::from_secs(1_000_000);

    fn at(seconds_after_obtaining: u64) -> SystemTime {
        SystemTime::UNIX_EPOCH + OBTAINED + Duration::from_secs(seconds_after_obtaining)
    }

    #[rstest]
    #[case::before_the_window(
        Policy::before_expiry(Duration::from_secs(60)),
        Some(3600),
        3539,
        Standing::Fresh
    )]
    #[case::window_opens(
        Policy::before_expiry(Duration::from_secs(60)),
        Some(3600),
        3540,
        Standing::Stale
    )]
    #[case::last_usable_second(
        Policy::before_expiry(Duration::from_secs(60)),
        Some(3600),
        3599,
        Standing::Stale
    )]
    #[case::expiry(
        Policy::before_expiry(Duration::from_secs(60)),
        Some(3600),
        3600,
        Standing::Expired
    )]
    #[case::lifetime_shorter_than_the_window(
        Policy::before_expiry(Duration::from_secs(60)),
        Some(30),
        0,
        Standing::Stale
    )]
    #[case::at_expiry_is_fresh_to_the_end(Policy::at_expiry(), Some(3600), 3599, Standing::Fresh)]
    #[case::at_expiry_expires(Policy::at_expiry(), Some(3600), 3600, Standing::Expired)]
    #[case::fraction_before(Policy::fraction_of_lifetime(3, 4), Some(900), 674, Standing::Fresh)]
    #[case::fraction_reached(Policy::fraction_of_lifetime(3, 4), Some(900), 675, Standing::Stale)]
    #[case::fraction_expired(Policy::fraction_of_lifetime(3, 4), Some(900), 900, Standing::Expired)]
    #[case::undated_is_held_for_good(
        Policy::before_expiry(Duration::from_secs(60)),
        None,
        1_000_000_000,
        Standing::Fresh
    )]
    #[case::undated_before_its_refresh(Policy::at_expiry().refresh_undated_after(Duration::from_secs(600)), None, 599, Standing::Fresh)]
    #[case::undated_never_expires(Policy::at_expiry().refresh_undated_after(Duration::from_secs(600)), None, 1_000_000_000, Standing::Stale)]
    #[case::dated_outlives_the_undated_hold(Policy::before_expiry(Duration::from_secs(60)).refresh_undated_after(Duration::from_secs(600)), Some(3600), 3539, Standing::Fresh)]
    fn a_credential_stands_by_its_expiry_and_the_policy_window(
        #[case] policy: Policy,
        #[case] lifetime: Option<u64>,
        #[case] age: u64,
        #[case] expected: Standing,
    ) {
        assert_eq!(policy.standing(at(0), lifetime.map(at), at(age)), expected);
    }

    #[rstest]
    #[case::before_expiry(
        Policy::before_expiry(Duration::from_secs(240)),
        Some(3600),
        Some(3360)
    )]
    #[case::fraction(Policy::fraction_of_lifetime(3, 4), Some(900), Some(675))]
    #[case::already_expired(Policy::fraction_of_lifetime(3, 4), Some(0), Some(0))]
    #[case::undated_without_a_refresh(Policy::at_expiry(), None, None)]
    #[case::undated_with_a_refresh(Policy::at_expiry().refresh_undated_after(Duration::from_secs(225)), None, Some(225))]
    #[case::dated_ignores_the_undated_hold(Policy::before_expiry(Duration::from_secs(60)).refresh_undated_after(Duration::from_secs(600)), Some(3600), Some(3540))]
    fn a_refresh_is_due_where_the_policy_puts_it(
        #[case] policy: Policy,
        #[case] lifetime: Option<u64>,
        #[case] expected: Option<u64>,
    ) {
        assert_eq!(policy.refresh_at(at(0), lifetime.map(at)), expected.map(at));
    }
}
