use std::convert::Infallible;

use litellm_host::{
    call::{CallOutput, HostedMachine, hosted_call},
    observation::ObservationSender,
    protocol::Protocol,
};

use crate::{
    DecisionsRoute, Error,
    types::{DecisionsReply, DecisionsRequest},
};

pub struct Decisions;

/// The request, read from what the host took of the call. Reading a body that carries images takes
/// longer than a host's event loop may be held, so the machine runs this off the caller's thread
pub type ReadRequest = Box<dyn FnOnce() -> Result<DecisionsRequest, Error> + Send>;

impl Protocol for Decisions {
    type Response = DecisionsReply;
    type Error = Error;
    type Request = ReadRequest;
    type HostCall = Infallible;
    type Chunk = Infallible;
    type StreamHead = Infallible;
}

impl DecisionsRoute {
    pub fn machine(
        self,
        read: ReadRequest,
        observers: Option<ObservationSender>,
    ) -> HostedMachine<Decisions> {
        hosted_call(
            read,
            observers,
            move |read: ReadRequest, _, interceptors, observers| async move {
                let request = tokio::task::spawn_blocking(read)
                    .await
                    .unwrap_or_else(|failed| std::panic::resume_unwind(failed.into_panic()))?;
                self.run(request, &interceptors, observers.as_ref())
                    .await
                    .map(CallOutput::Complete)
            },
        )
    }
}
