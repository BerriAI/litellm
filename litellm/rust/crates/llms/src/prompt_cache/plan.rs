//! Selects cache breakpoints that keep the provider's prompt rules valid.

use super::{
    format::CacheModel,
    lifetime::Lifetime,
    policy::Mark,
    prompt::{Prompt, Section},
    rules::{Rule, broken, remaining_breakpoints},
};

/// A breakpoint a policy aims at `section`. `later` is the longest lifetime a point the request
/// format renders after this one asks for, which the format reads from the policy alone so that
/// it is the same on every turn of a conversation.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate<'p> {
    pub(super) section: Section,
    pub(super) mark: &'p Mark,
    pub(super) later: Option<Lifetime>,
}

/// A breakpoint the plan keeps: the block of a section it goes on, the mark it writes and the
/// lifetime `model` gives that mark.
#[derive(Debug, PartialEq)]
pub(super) struct Placement<'p> {
    pub(super) section: Section,
    pub(super) block: usize,
    pub(super) mark: &'p Mark,
    pub(super) lifetime: Lifetime,
}

/// `prompt` with a breakpoint of `lifetime` on `section` and the block it goes on, or the first
/// rule that prompt breaks. `None` where the section has no block to mark.
fn tried<'a>(
    prompt: &Prompt<'a>,
    section: Section,
    lifetime: Lifetime,
    model: CacheModel,
) -> Option<Result<(Prompt<'a>, usize), Rule>> {
    let (next, block) = prompt.with_breakpoint(section, lifetime)?;
    let refused = broken(&next, model).next();
    Some(refused.map_or(Ok((next, block)), Err))
}

/// Each candidate, in the order the request format prefers them, is kept when the prompt with it
/// still holds every rule of `model`, so a prompt that already breaks one is sent as written. A
/// candidate asks for its mark's lifetime, or for the longer one a later point asks for where the
/// format wants longer lifetimes first. It is tried at the lifetime `model` gives that ask, then
/// at each other lifetime the model offers, so a rule that refuses one lifetime does not cost
/// the breakpoint. A breakpoint a rule sends for another lifetime, or leaves out, is warned
/// about.
pub(super) fn plan<'p>(
    candidates: impl IntoIterator<Item = Candidate<'p>>,
    mut prompt: Prompt<'_>,
    model: CacheModel,
) -> Vec<Placement<'p>> {
    let Some(mut remaining) = remaining_breakpoints(&prompt, model) else {
        return Vec::new();
    };
    let offered = model.limits.lifetimes;
    let longer_first = model.format.rules().contains(&Rule::LongerTtlFirst);
    let mut placements = Vec::new();
    for Candidate {
        section,
        mark,
        later,
    } in candidates
    {
        if remaining == 0 {
            break;
        }
        let wanted = mark
            .asked
            .max(later.filter(|_| longer_first))
            .map_or(offered.default, |asked| offered.covering(asked));
        let Some(first) = tried(&prompt, section, wanted, model) else {
            continue;
        };
        let kept = match first {
            Ok(fit) => Some((fit, wanted)),
            Err(by) => {
                let other = offered
                    .each()
                    .filter(|lifetime| *lifetime != wanted)
                    .find_map(|lifetime| {
                        tried(&prompt, section, lifetime, model)?
                            .ok()
                            .map(|fit| (fit, lifetime))
                    });
                match &other {
                    Some((_, sent)) => tracing::warn!(
                        "The cache breakpoint on {section:?} is sent for {sent:?}, since {by:?} refuses the {wanted:?} the deployment's injection points ask for."
                    ),
                    None => tracing::warn!(
                        "The cache breakpoint on {section:?} is left out, since {by:?} refuses it."
                    ),
                }
                other
            }
        };
        if let Some(((next, block), lifetime)) = kept {
            placements.push(Placement {
                section,
                block,
                mark,
                lifetime,
            });
            prompt = next;
            remaining -= 1;
        }
    }
    placements
}

#[cfg(test)]
mod tests {
    use litellm_llms_types::formats::messages::CacheControl;
    use rstest::rstest;

    use super::{Candidate, plan};
    use crate::prompt_cache::{
        CacheLimits,
        Lifetime::{self, FiveMinutes, OneHour, ThirtyMinutes, TwelveHours},
        Lifetimes, MarkFormat, Sections,
        format::CacheModel,
        policy::Mark,
        prompt::{
            Block, Part, Prompt,
            Section::{self, Message, System, Tools},
        },
    };

    const ONE_MARK: CacheLimits = CacheLimits {
        most_marks: 1,
        sections: Sections::ALL,
        lifetimes: Lifetimes {
            default: FiveMinutes,
            longer: Some(OneHour),
        },
    };
    const TWO_MARKS: CacheLimits = CacheLimits {
        most_marks: 2,
        ..ONE_MARK
    };
    const FIVE_MINUTES_ALONE: CacheLimits = CacheLimits {
        most_marks: 4,
        lifetimes: Lifetimes::FIVE_MINUTES_ALONE,
        ..ONE_MARK
    };
    const NOVA: CacheLimits = CacheLimits {
        sections: Sections {
            tools: false,
            ..Sections::ALL
        },
        ..FIVE_MINUTES_ALONE
    };
    const THIRTY_MINUTES_OR_TWELVE_HOURS: CacheLimits = CacheLimits {
        most_marks: 4,
        lifetimes: Lifetimes {
            default: ThirtyMinutes,
            longer: Some(TwelveHours),
        },
        ..ONE_MARK
    };

    fn part(section: Section, mark: Option<Lifetime>) -> Part<'static> {
        Part {
            section,
            role: None,
            blocks: vec![Block {
                takes_breakpoint: true,
                mark,
            }],
        }
    }

    /// Each candidate is its section, the lifetime its own point asks for and the longest one a
    /// later point asks for. The Anthropic and Bedrock prompt caching docs, read 2026-12-04, want
    /// "a 1-hour cache entry" to "appear before any 5-minute cache entries", and OpenAI's, read
    /// the same day, state no order and put no breakpoint on the instructions. The row limits are
    /// the shapes the Bedrock guide's model table lists.
    #[rstest]
    #[case::cache_control_takes_a_later_points_longer_ask(
        MarkFormat::CacheControl,
        CacheLimits::default(),
        vec![part(Message(0), None), part(Message(1), None)],
        vec![(Message(0), Some(FiveMinutes), Some(OneHour)), (Message(1), Some(OneHour), None)],
        vec![(Message(0), OneHour), (Message(1), OneHour)]
    )]
    #[case::prompt_cache_breakpoint_states_no_order_and_keeps_each_ask(
        MarkFormat::PromptCacheBreakpoint,
        CacheLimits::default(),
        vec![part(Message(0), None), part(Message(1), None)],
        vec![(Message(0), Some(FiveMinutes), Some(OneHour)), (Message(1), Some(OneHour), None)],
        vec![(Message(0), FiveMinutes), (Message(1), OneHour)]
    )]
    #[case::prompt_cache_breakpoint_leaves_the_instructions_out(
        MarkFormat::PromptCacheBreakpoint,
        THIRTY_MINUTES_OR_TWELVE_HOURS,
        vec![part(System, None), part(Message(0), None), part(Message(1), None)],
        vec![(System, Some(OneHour), None), (Message(0), None, None), (Message(1), Some(OneHour), None)],
        vec![(Message(0), ThirtyMinutes), (Message(1), TwelveHours)]
    )]
    #[case::a_row_with_five_minutes_alone_has_no_other_lifetime_to_try(
        MarkFormat::CacheControl,
        FIVE_MINUTES_ALONE,
        vec![part(System, None), part(Message(0), Some(OneHour))],
        vec![(System, None, None)],
        vec![]
    )]
    #[case::a_tool_point_keeps_the_longer_ask_of_a_point_the_limit_cuts(
        MarkFormat::CachePoint,
        ONE_MARK,
        vec![part(Tools, None), part(System, None)],
        vec![(Tools, Some(FiveMinutes), Some(OneHour)), (System, Some(OneHour), None)],
        vec![(Tools, OneHour)]
    )]
    #[case::a_shortened_point_takes_the_last_slot(
        MarkFormat::CachePoint,
        TWO_MARKS,
        vec![part(Tools, Some(FiveMinutes)), part(System, None), part(Message(0), None)],
        vec![(System, Some(OneHour), None), (Message(0), Some(FiveMinutes), None)],
        vec![(System, FiveMinutes)]
    )]
    #[case::nova_takes_no_tool_point_and_five_minutes_on_the_rest(
        MarkFormat::CachePoint,
        NOVA,
        vec![part(Tools, None), part(System, None), part(Message(0), None)],
        vec![(Tools, Some(FiveMinutes), Some(OneHour)), (System, Some(OneHour), None), (Message(0), None, None)],
        vec![(System, FiveMinutes), (Message(0), FiveMinutes)]
    )]
    fn a_candidate_is_placed_for_the_lifetime_its_format_and_its_row_leave_it(
        #[case] format: MarkFormat,
        #[case] limits: CacheLimits,
        #[case] parts: Vec<Part<'static>>,
        #[case] asks: Vec<(Section, Option<Lifetime>, Option<Lifetime>)>,
        #[case] placed: Vec<(Section, Lifetime)>,
    ) {
        let marks: Vec<Mark> = asks
            .iter()
            .map(|(_, asked, _)| Mark {
                asked: *asked,
                control: CacheControl::default(),
            })
            .collect();
        let candidates = asks
            .iter()
            .zip(&marks)
            .map(|((section, _, later), mark)| Candidate {
                section: *section,
                mark,
                later: *later,
            });
        let prompt = Prompt {
            parts,
            automatic: None,
        };

        let placements = plan(candidates, prompt, CacheModel { format, limits });

        assert_eq!(
            placements
                .iter()
                .map(|placement| (placement.section, placement.lifetime))
                .collect::<Vec<_>>(),
            placed
        );
    }
}
