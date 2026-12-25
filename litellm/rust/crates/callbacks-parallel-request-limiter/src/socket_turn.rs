//! What one Responses WebSocket turn reserves on each token window it checks. Every window takes
//! the turn's own estimate plus as much of the conversation's history as still fits under that
//! window's limit, so a long conversation holds a whole window rather than being refused on every
//! turn. The history is what the window's settlement charges for the response the turn continues:
//! its uncached tokens, or its cached input too on a team model limit that counts cached tokens.
//! The team PTU share weighs the estimate the way an HTTP call's reservation does and refuses a
//! turn that can never fit it.

use std::{collections::BTreeSet, time::Duration};

use litellm_callbacks::Abort;
use litellm_redis_store::{
    Number,
    rate_limits::{Increment, Kind},
};
use serde::Deserialize;

use crate::{
    descriptor::{Descriptor, PTU_TEAM},
    engine::{GuardedOp, Op, Unverifiable},
    ptu::Ceiling,
    refusal,
    status::{Response, WindowIdentity},
};

/// A turn's estimated input and output tokens and the tokens of the history it continues, uncached
/// and with its cached input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct TurnTokens {
    pub input_tokens: i64,
    pub output_tokens: i64,
    #[serde(default)]
    pub history_tokens: i64,
    #[serde(default)]
    pub history_tokens_with_cached: i64,
}

/// The reservation's response and, once admitted, the guarded increments that give each window
/// back exactly what the turn reserved on it.
#[derive(Clone, Debug, PartialEq)]
pub struct ReservedTurn {
    pub response: Response,
    pub refunds: Vec<Op>,
}

/// The turn's frame plus as much of its history as still fits under `limit` once the frame is
/// counted, all of it without a limit.
pub fn frame_with_history(frame: i64, history: i64, limit: Option<i64>) -> i64 {
    let headroom = limit.map_or(i64::MAX, |limit| limit.saturating_sub(frame).max(0));
    frame.saturating_add(history.max(0).min(headroom))
}

fn turn_amount(
    descriptor: &Descriptor,
    ceiling: Option<&Ceiling>,
    turn: TurnTokens,
    cached_counting_scopes: &BTreeSet<(String, String)>,
) -> Result<i64, Box<Abort>> {
    let frame = match ceiling {
        Some(ceiling) if descriptor.key == PTU_TEAM => {
            let weighted = ceiling.estimate(turn.input_tokens, turn.output_tokens);
            if weighted > ceiling.tpm_limit {
                return Err(Box::new(refusal::ptu_share_exceeded(
                    ceiling,
                    &weighted.to_string(),
                )));
            }
            weighted
        }
        _ => turn.input_tokens.saturating_add(turn.output_tokens).max(1),
    };
    let history =
        if cached_counting_scopes.contains(&(descriptor.key.clone(), descriptor.value.clone())) {
            turn.history_tokens_with_cached
        } else {
            turn.history_tokens
        };
    Ok(frame_with_history(
        frame,
        history,
        descriptor.limits().tokens_per_unit,
    ))
}

/// The tokens the turn reserves on each descriptor, or the PTU refusal of a turn too large for
/// the team's share.
pub fn turn_amounts(
    descriptors: &[Descriptor],
    ceiling: Option<&Ceiling>,
    turn: TurnTokens,
    cached_counting_scopes: &BTreeSet<(String, String)>,
) -> Result<Vec<i64>, Box<Abort>> {
    descriptors
        .iter()
        .map(|descriptor| turn_amount(descriptor, ceiling, turn, cached_counting_scopes))
        .collect()
}

/// Gives every token window the reservation opened back the sum the turn reserved on it.
pub fn turn_refunds(
    descriptors: &[Descriptor],
    amounts: &[i64],
    windows: &[WindowIdentity],
    window_size: i64,
) -> Vec<Op> {
    windows
        .iter()
        .filter(|window| window.counter.kind == Kind::Tokens)
        .map(|window| {
            let reserved: i64 = descriptors
                .iter()
                .zip(amounts)
                .filter(|(descriptor, _)| descriptor.scope() == window.counter.scope)
                .map(|(_, amount)| *amount)
                .sum();
            Op::Guarded(GuardedOp {
                increment: Increment {
                    counter: window.counter.clone(),
                    amount: Number::Int(-reserved),
                    ttl: Some(Duration::from_secs(window_size.max(0).unsigned_abs())),
                },
                expected_window_start: window.window_start.clone(),
                backend: window.backend,
            })
        })
        .collect()
}

/// The reservation's response with the refunds of an admitted turn, none for a refused one.
pub fn reserved_turn(
    response: Result<Response, Unverifiable>,
    descriptors: &[Descriptor],
    amounts: &[i64],
    window_size: i64,
) -> Result<ReservedTurn, Unverifiable> {
    response.map(|response| ReservedTurn {
        refunds: if response.is_over() {
            Vec::new()
        } else {
            turn_refunds(descriptors, amounts, response.windows(), window_size)
        },
        response,
    })
}

#[cfg(test)]
mod tests {
    use litellm_redis_store::rate_limits::{Counter, Scope};
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::{refusal::PTU_SHARE_EXCEEDED, status::Backend};

    fn descriptors(value: serde_json::Value) -> Vec<Descriptor> {
        serde_json::from_value(value).unwrap()
    }

    fn ceiling() -> Ceiling {
        Ceiling {
            model_group: "gpt".into(),
            tpm_limit: 15_000,
            output_to_input_ratio: 4.0,
            cached_input_ratio: 0.0,
        }
    }

    fn turn(input_tokens: i64, output_tokens: i64, history_tokens: i64) -> TurnTokens {
        TurnTokens {
            input_tokens,
            output_tokens,
            history_tokens,
            history_tokens_with_cached: history_tokens,
        }
    }

    fn no_cached_counting_scopes() -> BTreeSet<(String, String)> {
        BTreeSet::new()
    }

    fn key_window(limit: i64) -> Vec<Descriptor> {
        descriptors(
            json!([{"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": limit}}]),
        )
    }

    fn ptu_window() -> Vec<Descriptor> {
        descriptors(
            json!([{"key": "model_per_team_ptu", "value": "t:gpt", "rate_limit": {"tokens_per_unit": 15_000}}]),
        )
    }

    #[rstest]
    #[case::history_that_fits_is_reserved_whole(key_window(2000), turn(400, 100, 300), vec![800])]
    #[case::history_is_capped_at_what_the_frame_leaves(key_window(1000), turn(400, 100, 5000), vec![1000])]
    #[case::a_frame_over_the_limit_reserves_no_history(key_window(300), turn(400, 100, 5000), vec![500])]
    #[case::negative_history_reserves_nothing_extra(key_window(1000), turn(400, 100, -50), vec![500])]
    #[case::an_empty_estimate_still_reserves_one(key_window(1000), turn(0, 0, 0), vec![1])]
    #[case::the_ptu_share_weighs_output(ptu_window(), turn(2000, 2000, 0), vec![10_000])]
    #[case::the_ptu_share_caps_history_as_input(ptu_window(), turn(2000, 2000, 9000), vec![15_000])]
    fn a_turn_reserves_its_frame_and_the_history_that_still_fits(
        #[case] descriptors: Vec<Descriptor>,
        #[case] turn: TurnTokens,
        #[case] reserved: Vec<i64>,
    ) {
        assert_eq!(
            turn_amounts(
                &descriptors,
                Some(&ceiling()),
                turn,
                &no_cached_counting_scopes()
            ),
            Ok(reserved)
        );
    }

    #[rstest]
    fn each_window_reserves_against_its_own_limit() {
        let windows = descriptors(json!([
            {"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 1000}},
            {"key": "model_per_team_ptu", "value": "t:gpt", "rate_limit": {"tokens_per_unit": 15_000}},
        ]));
        assert_eq!(
            turn_amounts(
                &windows,
                Some(&ceiling()),
                turn(200, 100, 3000),
                &no_cached_counting_scopes()
            ),
            Ok(vec![1000, 3600])
        );
    }

    fn key_and_cached_counting_team_windows(team_limit: i64) -> Vec<Descriptor> {
        descriptors(json!([
            {"key": "api_key", "value": "k", "rate_limit": {"tokens_per_unit": 100_000}},
            {"key": "model_per_team", "value": "t:gpt", "rate_limit": {"tokens_per_unit": team_limit}},
        ]))
    }

    #[rstest]
    #[case::the_team_window_reserves_the_cached_history(100_000, vec![500 + 25, 500 + 14_371])]
    #[case::cached_history_past_the_team_limit_is_capped(5000, vec![500 + 25, 5000])]
    fn only_a_window_that_counts_cached_tokens_reserves_the_cached_history(
        #[case] team_limit: i64,
        #[case] reserved: Vec<i64>,
    ) {
        let counting_cached = BTreeSet::from([("model_per_team".to_owned(), "t:gpt".to_owned())]);
        let continued = TurnTokens {
            input_tokens: 400,
            output_tokens: 100,
            history_tokens: 25,
            history_tokens_with_cached: 14_371,
        };
        assert_eq!(
            turn_amounts(
                &key_and_cached_counting_team_windows(team_limit),
                None,
                continued,
                &counting_cached
            ),
            Ok(reserved)
        );
    }

    #[rstest]
    fn a_turn_too_large_for_the_ptu_share_can_never_be_admitted() {
        let refused = turn_amounts(
            &ptu_window(),
            Some(&ceiling()),
            turn(2000, 4000, 0),
            &no_cached_counting_scopes(),
        )
        .unwrap_err();
        let error = refused.error.as_ref().unwrap();
        assert_eq!(
            (
                refused.status,
                error.kind.as_str(),
                &error.fields["needed_tokens"]
            ),
            (400, PTU_SHARE_EXCEEDED, &json!("18000"))
        );
        assert!(refused.message.contains("so it can never be admitted"));
    }

    fn window(descriptor: &str, kind: Kind) -> WindowIdentity {
        WindowIdentity {
            counter: Counter {
                scope: Scope {
                    descriptor: descriptor.into(),
                    value: "v".into(),
                },
                kind,
            },
            window_start: "1700000000".into(),
            backend: Backend::Local,
        }
    }

    fn refund(descriptor: &str, amount: i64) -> Op {
        Op::Guarded(GuardedOp {
            increment: Increment {
                counter: window(descriptor, Kind::Tokens).counter,
                amount: Number::Int(-amount),
                ttl: Some(Duration::from_secs(60)),
            },
            expected_window_start: "1700000000".into(),
            backend: Backend::Local,
        })
    }

    #[rstest]
    fn each_token_window_gets_back_what_the_turn_reserved_on_it() {
        let reserved_on = descriptors(json!([
            {"key": "api_key", "value": "v", "rate_limit": {"tokens_per_unit": 1000}},
            {"key": "team", "value": "v", "rate_limit": {"tokens_per_unit": 9000}},
            {"key": "api_key", "value": "v", "rate_limit": {"tokens_per_unit": 1000}},
        ]));
        assert_eq!(
            turn_refunds(
                &reserved_on,
                &[700, 900, 300],
                &[
                    window("api_key", Kind::Tokens),
                    window("team", Kind::Tokens),
                    window("team", Kind::Requests),
                ],
                60,
            ),
            vec![refund("api_key", 1000), refund("team", 900)]
        );
    }
}
