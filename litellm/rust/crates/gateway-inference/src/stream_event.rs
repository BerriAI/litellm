//! What one event of a stream says, in the words the shared stream code asks in. Each streaming
//! route reads the events of its own format into a [`Reading`], and names that reader to
//! `stream_outcome`, for the tokens and the failure it tells the router, and to `stream_hold`, for
//! whether the stream has begun to answer.

use litellm_core_utils::core_helpers::usage_from_parts;
use litellm_host::interceptors::Cost;
use litellm_llms_types::formats::chat_completions::ChatCompletionsUsage;

/// The tokens an event's `usage` counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    pub(crate) input_tokens: Option<u64>,
    pub(crate) output_tokens: Option<u64>,
    pub(crate) cache_creation_input_tokens: Option<u64>,
    pub(crate) cache_read_input_tokens: Option<u64>,
}

impl Counts {
    /// These counts over `earlier` ones, a count this event does not carry kept from them. A later prompt count of 0
    /// is a gateway's placeholder for one it does not carry, where a later output count of 0 is the output.
    pub(crate) fn over(self, earlier: Self) -> Self {
        let prompt = |later: Option<u64>, earlier| later.filter(|count| *count > 0).or(earlier);
        Self {
            input_tokens: prompt(self.input_tokens, earlier.input_tokens),
            output_tokens: self.output_tokens.or(earlier.output_tokens),
            cache_creation_input_tokens: prompt(
                self.cache_creation_input_tokens,
                earlier.cache_creation_input_tokens,
            ),
            cache_read_input_tokens: prompt(
                self.cache_read_input_tokens,
                earlier.cache_read_input_tokens,
            ),
        }
    }

    /// The counts as Python's litellm `Usage` holds a Messages answer's: the cache tokens folded
    /// into `prompt_tokens`, the reads also named as `cached_tokens`.
    pub(crate) fn messages_usage(self) -> ChatCompletionsUsage {
        usage_from_parts(
            self.input_tokens.unwrap_or(0),
            self.output_tokens.unwrap_or(0),
            self.cache_read_input_tokens.unwrap_or(0),
            self.cache_creation_input_tokens.unwrap_or(0),
        )
    }

    /// These counts with the output tokens the route priced the stream at through `cost`, in place of what the
    /// stream's blocks told: the placeholder of a stream that ended before its final usage, or the output a client
    /// that dropped the stream had not read up to yet, though its meter read it in the same chunk.
    pub(crate) fn with_priced_output(self, cost: Option<&Cost>) -> Self {
        let recounted = match cost {
            Some(Cost::Metered(meter)) => {
                meter.settled_cost().and_then(|priced| priced.output_tokens)
            }
            Some(Cost::Priced(priced)) => priced.output_tokens,
            _ => None,
        };
        Self {
            output_tokens: recounted.or(self.output_tokens),
            ..self
        }
    }

    /// The input plus the output, the input with the cache tokens Anthropic reports beside it.
    pub(crate) fn total(self) -> u64 {
        self.messages_usage().total_tokens
    }
}

/// What an event says about how far its stream has come.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Nothing a client would miss if another attempt answered instead.
    Lifecycle,
    /// Generated output: the stream is the answer from here on.
    Content,
    /// The provider's error. `status` and `data` are what the provider answers a request with
    /// when it fails the same way before any stream.
    Failed { status: u16, data: String },
}

/// What one event of a stream says.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub kind: Kind,
    pub usage: Option<Counts>,
}

impl Reading {
    pub(crate) fn lifecycle(usage: Option<impl Into<Counts>>) -> Self {
        Self {
            kind: Kind::Lifecycle,
            usage: usage.map(Into::into),
        }
    }

    pub(crate) fn of(kind: Kind) -> Self {
        Self { kind, usage: None }
    }
}

/// Reads the data of one event of a format's stream.
pub type Read = fn(&str) -> Reading;

#[cfg(test)]
mod tests {
    use litellm_cost::receipt::Receipt;
    use litellm_host::interceptors::{PricedCost, StreamMeter};
    use rstest::rstest;

    use super::*;

    fn metered(output_tokens: Option<u64>) -> Cost {
        let meter = StreamMeter::default();
        meter.settle(PricedCost {
            receipt: Receipt::of_total(1.0),
            service_tier: None,
            data_residency: None,
            output_tokens,
        });
        Cost::Metered(meter)
    }

    /// A stream cut short reports `message_start`'s placeholder of 2 output tokens, which the
    /// output its meter counted replaces, so the spend log and the limits count what was billed.
    #[rstest]
    #[case::a_final_usage_zeroing_the_prompt_counts(Some(0), Some(50), Some(1_000), Some(50))]
    #[case::a_final_usage_without_the_prompt_counts(None, Some(50), Some(1_000), Some(50))]
    #[case::a_final_usage_restating_the_prompt_counts(Some(1_200), Some(50), Some(1_200), Some(50))]
    #[case::a_final_usage_reporting_no_output(None, Some(0), Some(1_000), Some(0))]
    fn a_later_usage_keeps_the_prompt_counts_it_does_not_carry(
        #[case] later_prompt: Option<u64>,
        #[case] later_output: Option<u64>,
        #[case] prompt: Option<u64>,
        #[case] output: Option<u64>,
    ) {
        let started = Counts {
            input_tokens: Some(1_000),
            output_tokens: Some(2),
            cache_creation_input_tokens: Some(1_000),
            cache_read_input_tokens: Some(1_000),
        };
        let later = Counts {
            input_tokens: later_prompt,
            output_tokens: later_output,
            cache_creation_input_tokens: later_prompt,
            cache_read_input_tokens: later_prompt,
        };
        assert_eq!(
            later.over(started),
            Counts {
                input_tokens: prompt,
                output_tokens: output,
                cache_creation_input_tokens: prompt,
                cache_read_input_tokens: prompt,
            }
        );
    }

    #[rstest]
    #[case::a_meter_that_counted_the_output(Some(metered(Some(11))), Some(11))]
    #[case::a_meter_that_names_no_output(Some(metered(None)), Some(2))]
    #[case::a_meter_that_never_settled(Some(Cost::Metered(StreamMeter::default())), Some(2))]
    #[case::no_meter(None, Some(2))]
    fn the_output_a_meter_counted_replaces_the_streams_placeholder(
        #[case] cost: Option<Cost>,
        #[case] output_tokens: Option<u64>,
    ) {
        let reported = Counts {
            input_tokens: Some(1000),
            output_tokens: Some(2),
            ..Counts::default()
        };

        assert_eq!(
            reported.with_priced_output(cost.as_ref()),
            Counts {
                output_tokens,
                ..reported
            }
        );
    }
}
