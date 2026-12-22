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

impl Protocol for Decisions {
    type Response = DecisionsReply;
    type Error = Error;
    type Request = DecisionsRequest;
    type HostCall = Infallible;
    type Chunk = Infallible;
    type StreamHead = Infallible;
}

impl DecisionsRoute {
    pub fn machine(
        self,
        request: DecisionsRequest,
        observers: Option<ObservationSender>,
    ) -> HostedMachine<Decisions> {
        hosted_call(
            request,
            observers,
            move |request, _, interceptors, observers| async move {
                self.run(request, &interceptors, observers.as_ref())
                    .await
                    .map(CallOutput::Complete)
            },
        )
    }
}
