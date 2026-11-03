//! Hedged execution (`fastest_response`, design §8.3, D39): up to `max_parallel` attempts of one
//! group run at once, each started `hedge_delay_ms` after the previous one. The first attempt to
//! pass its commit point is served and every other one is cancelled and settled before the call
//! goes on, so that nothing of a loser stays reserved, in flight or open towards the client.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use futures_util::stream::FuturesUnordered;
use futures_util::{FutureExt, StreamExt};
use litellm_domain::admission::models::ResolvedModel;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::router::commit::AttemptState;
use litellm_domain::router::policy::Hedge;
use tokio_util::sync::CancellationToken;

use super::CallEndpoint;
use super::attempt::{AttemptEnd, DriveState, Served, Stop};
use super::pipeline::{CallPipeline, Frozen};
use super::stream::wait_until;
use crate::admission::Ticket;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::router::RouteDecision;

/// An attempt that is routed and admitted and waits to run.
pub(super) struct Launch {
    pub(super) decision: RouteDecision,
    pub(super) ticket: Ticket,
    pub(super) attempt: u16,
}

type Finished<E> = (usize, Result<AttemptEnd<E>, AppError>);

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Runs one round of hedged attempts of `target`, `first` being the attempt already routed
    /// and admitted. Returns the attempt that committed first; when none did, the failure of the
    /// last attempt that failed (every deployment tried is left in `excluded`), or the error that
    /// ended an attempt for good. A loser is cancelled through its own token and awaited, and a
    /// token that is already cancelled wins the race against anything the loser had ready, so
    /// a loser never comes back open.
    pub(super) async fn run_hedged(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        st: &mut DriveState,
        excluded: &mut BTreeSet<DeploymentId>,
        hedge: Hedge,
        first: Launch,
    ) -> Result<AttemptEnd<E>, AppError> {
        let path = st.path.clone();
        let max = usize::try_from(hedge.max_parallel).unwrap_or(usize::MAX);
        let delay = Duration::from_millis(hedge.hedge_delay_ms);
        let round = CancellationToken::new();
        let mut running = FuturesUnordered::new();
        let mut tokens: BTreeMap<usize, CancellationToken> = BTreeMap::new();
        let mut states: BTreeMap<usize, AttemptState> = BTreeMap::new();
        let mut result: Result<AttemptEnd<E>, AppError> =
            Err(AppError::Internal("no hedged attempt ran"));
        let mut ended_for_good = false;
        let mut won: Option<Served<E>> = None;
        let mut ready = Some(first);
        let mut next_at: Option<tokio::time::Instant> = None;
        loop {
            if let Some(launch) = ready.take() {
                excluded.insert(launch.decision.deployment.id);
                let index = tokens.len();
                let token = f.cancel.child_token();
                tokens.insert(index, token.clone());
                states.insert(index, AttemptState::Buffering);
                running.push(
                    self.hedged_attempt(f, target, &path, index, (token, round.clone()), launch)
                        .boxed(),
                );
                next_at = (tokens.len() < max).then(|| tokio::time::Instant::now() + delay);
            }
            if running.is_empty() {
                break;
            }
            tokio::select! {
                biased;
                Some((index, ended)) = running.next() => match ended {
                    Ok(AttemptEnd::Served(attempt)) => {
                        states.insert(index, AttemptState::Committed { order: 0 });
                        won = Some(attempt);
                        break;
                    }
                    Ok(AttemptEnd::Failed { error, deployment }) => {
                        states.insert(index, AttemptState::Failed);
                        if !ended_for_good {
                            result = Ok(AttemptEnd::Failed { error, deployment });
                        }
                    }
                    Err(error) => {
                        states.insert(index, AttemptState::Failed);
                        if !ended_for_good {
                            result = Err(error);
                            ended_for_good = true;
                        }
                    }
                },
                () = wait_until(next_at) => {
                    next_at = None;
                    ready = self.hedge_launch(f, target, st, excluded).await;
                }
            }
        }
        let Some(won) = won else {
            return result;
        };
        let losers = Hedge::losers_to_cancel(&Self::slice(&states));
        tokens
            .iter()
            .filter(|(index, _)| losers.contains(index))
            .for_each(|(_, token)| token.cancel());
        while running.next().await.is_some() {}
        Ok(AttemptEnd::Served(won))
    }

    /// The states of the attempts in the order they started, which is what `Hedge` indexes.
    fn slice(states: &BTreeMap<usize, AttemptState>) -> Vec<AttemptState> {
        states.values().copied().collect()
    }

    /// One attempt of the round. `tokens` are its own stop token and the round's token: a
    /// blocking `during_call` plugin that rejects cancels the round's, and with it the upstream
    /// of every attempt in flight.
    async fn hedged_attempt(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        path: &[ModelGroupId],
        index: usize,
        (token, round): (CancellationToken, CancellationToken),
        launch: Launch,
    ) -> Finished<E> {
        let Launch {
            decision,
            ticket,
            attempt,
        } = launch;
        let stop = Stop {
            token: &token,
            abort_open: true,
            upstream: Some(&round),
        };
        let ended = self
            .run_attempt(
                f,
                target,
                decision,
                ticket,
                attempt,
                path,
                path.len() > 1,
                None,
                stop,
            )
            .await;
        (index, ended)
    }

    /// The next hedged attempt: routed to a deployment not tried yet and admitted on its own. A
    /// request budget that is spent, no deployment left or an admission that refuses (budget,
    /// rate limit) means no further attempt, not a failed call.
    async fn hedge_launch(
        &self,
        f: &Frozen<E>,
        target: &ResolvedModel,
        st: &mut DriveState,
        excluded: &mut BTreeSet<DeploymentId>,
    ) -> Option<Launch> {
        if Instant::now() >= f.deadline {
            return None;
        }
        let decision = match self.route_open(f, target, st, excluded, None).await {
            Ok(decision) => decision,
            Err(error) => {
                tracing::debug!(event = "hedge_attempt_not_routed", ?error);
                return None;
            }
        };
        match self.ticket_for(f, target, &decision, st).await {
            Ok((ticket, attempt)) => Some(Launch {
                decision,
                ticket,
                attempt,
            }),
            Err(error) => {
                tracing::debug!(event = "hedge_attempt_not_admitted", %error);
                None
            }
        }
    }
}
