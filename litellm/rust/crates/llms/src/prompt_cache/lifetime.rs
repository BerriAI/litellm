//! How long a cache entry lives, as the planner reads it whatever a request format spells it.

/// A cache lifetime some provider offers, shortest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Lifetime {
    FiveMinutes,
    ThirtyMinutes,
    OneHour,
    TwelveHours,
}

/// What a row offers on a route. A mark with no ttl gets `default`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lifetimes {
    pub default: Lifetime,
    pub longer: Option<Lifetime>,
}

impl Lifetimes {
    /// Every lifetime offered, the default first.
    pub(super) fn each(self) -> impl Iterator<Item = Lifetime> {
        [self.default].into_iter().chain(self.longer)
    }

    /// The shortest offered lifetime that lasts at least `asked`, else `default`.
    pub fn covering(self, asked: Lifetime) -> Lifetime {
        self.each()
            .filter(|offered| *offered >= asked)
            .min()
            .unwrap_or(self.default)
    }
}

#[cfg(test)]
impl Lifetimes {
    pub(super) const FIVE_MINUTES_ALONE: Self = Self {
        default: Lifetime::FiveMinutes,
        longer: None,
    };
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{
        Lifetime::{self, FiveMinutes, OneHour, ThirtyMinutes, TwelveHours},
        Lifetimes,
    };

    const CLAUDE: Lifetimes = Lifetimes {
        default: FiveMinutes,
        longer: Some(OneHour),
    };
    const NOVA: Lifetimes = Lifetimes::FIVE_MINUTES_ALONE;
    const OPENAI_RESPONSES: Lifetimes = Lifetimes {
        default: ThirtyMinutes,
        longer: Some(TwelveHours),
    };
    const BEDROCK_GPT: Lifetimes = Lifetimes {
        default: ThirtyMinutes,
        longer: None,
    };

    /// The lifetimes the Anthropic, Bedrock and OpenAI prompt caching docs list for each row,
    /// read 2026-12-04. An hour asked of OpenAI Responses is sent as twelve, as Python's
    /// `responses_prompt_cache_breakpoint_for` sends it.
    #[rstest]
    #[case::claude_takes_five_minutes(CLAUDE, FiveMinutes, FiveMinutes)]
    #[case::claude_takes_an_hour(CLAUDE, OneHour, OneHour)]
    #[case::claude_rounds_thirty_minutes_up_to_its_hour(CLAUDE, ThirtyMinutes, OneHour)]
    #[case::claude_has_nothing_as_long_as_twelve_hours(CLAUDE, TwelveHours, FiveMinutes)]
    #[case::nova_has_five_minutes_alone(NOVA, OneHour, FiveMinutes)]
    #[case::openai_responses_rounds_an_hour_up_to_twelve(OPENAI_RESPONSES, OneHour, TwelveHours)]
    #[case::openai_responses_takes_thirty_minutes(OPENAI_RESPONSES, ThirtyMinutes, ThirtyMinutes)]
    #[case::bedrock_gpt_has_thirty_minutes_alone(BEDROCK_GPT, OneHour, ThirtyMinutes)]
    #[case::five_minutes_asked_of_a_thirty_minute_row(BEDROCK_GPT, FiveMinutes, ThirtyMinutes)]
    fn an_ask_gets_the_shortest_offered_lifetime_that_covers_it(
        #[case] offered: Lifetimes,
        #[case] asked: Lifetime,
        #[case] sent: Lifetime,
    ) {
        assert_eq!(offered.covering(asked), sent);
    }
}
