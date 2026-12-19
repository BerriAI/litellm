use std::future::Future;

use litellm_host::protocol::Protocol;

pub trait HostCallHandler<P: Protocol>: Send + Sync {
    fn handle_host_call(
        &self,
        call: P::HostCall,
    ) -> impl Future<Output = Result<(), P::Error>> + Send;

    /// Whether this handler answers host calls. A stream is taken whole only by a driver whose
    /// handler answers none, since a taken stream is read with no driver left to answer it.
    fn handles_calls(&self) -> bool {
        true
    }
}

impl<P: Protocol, T: HostCallHandler<P> + ?Sized> HostCallHandler<P> for &T {
    fn handle_host_call(
        &self,
        call: P::HostCall,
    ) -> impl Future<Output = Result<(), P::Error>> + Send {
        (**self).handle_host_call(call)
    }
}

/// A host that serves no host calls. It drops each one unanswered, which the call sees as
/// abandoned.
impl<P: Protocol> HostCallHandler<P> for () {
    async fn handle_host_call(&self, call: P::HostCall) -> Result<(), P::Error> {
        drop(call);
        Ok(())
    }

    fn handles_calls(&self) -> bool {
        false
    }
}
