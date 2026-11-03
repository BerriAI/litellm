//! A `mock_response` served as a stream (A.3.13.6): the endpoint synthesizes the chunks of a
//! whole answer, which then take the same way as an upstream's: through the commit point, the
//! plugins and the settlement of a stream. No deployment is called, so the operation reserved at
//! admission settles at zero as a mock does, whatever the stream's end.

use std::time::Instant;

use futures_util::StreamExt;
use litellm_domain::controls::MockControls;
use litellm_ports::config::{DeploymentRow, ModelGroupRow};
use litellm_ports::provider::StreamItem;
use tokio_util::sync::CancellationToken;

use super::attempt::{AttemptEnd, Served};
use super::pipeline::{CallPipeline, Frozen, Observed, first_key};
use super::settle::Admitted;
use super::stream::{LiveAttempt, UpstreamStream};
use super::{CallEndpoint, CallResponse};
use crate::admission::Ticket;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;

/// What a mock stream's attempt can only end in if the synthesized chunks held an error event or
/// the attempt were a plain call, neither of which a mock has.
fn not_open() -> AppError {
    AppError::Internal("a mock stream did not open")
}

/// How many characters of the answer one synthesized content chunk carries.
const MOCK_CHUNK_CHARS: usize = 8;

/// `text` cut into the content chunks of a mock stream.
pub(super) fn pieces(text: &str) -> Vec<String> {
    text.chars()
        .collect::<Vec<_>>()
        .chunks(MOCK_CHUNK_CHARS)
        .map(|piece| piece.iter().collect())
        .collect()
}

impl<E: CallEndpoint, A: ApiAuthentication + 'static> CallPipeline<E, A> {
    /// Serves a streamed mock on the call's reserved operation.
    pub(super) async fn serve_mock_stream(
        &self,
        f: Frozen<E>,
        row: &ModelGroupRow,
        ticket: Ticket,
        mock: MockControls,
        seen: &mut Observed,
    ) -> Result<CallResponse<E>, AppError> {
        let (deployment, admitted, upstream) = match self.mock_chunks(&f, &ticket, &mock) {
            Ok(prepared) => prepared,
            Err(error) => {
                self.svc.admission.abandon(ticket).await;
                return Err(error);
            }
        };
        let live = LiveAttempt {
            ticket,
            admitted,
            in_flight: None,
            mock: true,
            probe: false,
            family: deployment.provider.clone(),
            deployment,
            fallback: false,
            started: Instant::now(),
            upstream_cancel: CancellationToken::new(),
            path: vec![f.requested.group],
        };
        let ended = self
            .stream_attempt(&f, &f.requested, upstream, live, &f.cancel)
            .await?;
        #[rustfmt::skip]
        let AttemptEnd::Served(Served::Stream(success)) = ended else { return Err(not_open()) };
        self.begin_stream(f, row, *success, seen).await
    }

    /// The deployment a mock names, its reserved operation and the synthesized stream.
    fn mock_chunks(
        &self,
        f: &Frozen<E>,
        ticket: &Ticket,
        mock: &MockControls,
    ) -> Result<(DeploymentRow, Admitted, UpstreamStream<E::Chunk>), AppError> {
        let (deployment, id, created) = self.mock_target(f)?;
        let chunks = E::mock_chunks(E::model(&f.req), mock, &id, created)
            .map_err(|_| AppError::Internal("mock response"))?;
        let admitted = Admitted::of(ticket, &first_key(f))?;
        let upstream = futures_util::stream::iter(
            chunks.into_iter().map(|chunk| Ok(StreamItem::Event(chunk))),
        )
        .boxed();
        Ok((deployment, admitted, upstream))
    }
}
