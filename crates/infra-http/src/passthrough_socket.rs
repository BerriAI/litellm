//! The egress of the WebSocket passthrough (design §8.18.9): the endpoint's handshake goes
//! through the shared [`HttpSocketDialer`], which owns the URL policy, the address checks and the
//! handshake rules.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_ports::passthrough::{
    PassthroughSocketUpstream, SocketRequest, UpstreamFault, UpstreamSocket,
};
use litellm_ports::session::{DialRequest, SocketDialer};

use crate::error::HttpError;
use crate::policy::UrlPolicy;
use crate::resolver::NameResolver;
use crate::ws::HttpSocketDialer;

pub struct HttpPassthroughSocket {
    dialer: HttpSocketDialer,
}

impl HttpPassthroughSocket {
    /// See [`HttpSocketDialer::new`].
    pub fn new(
        resolver: Arc<dyn NameResolver>,
        global_policy: UrlPolicy,
        connect_timeout: Duration,
        proxy_required: bool,
    ) -> Result<HttpPassthroughSocket, HttpError> {
        Ok(HttpPassthroughSocket {
            dialer: HttpSocketDialer::new(
                resolver,
                global_policy,
                connect_timeout,
                proxy_required,
            )?,
        })
    }
}

impl PassthroughSocketUpstream for HttpPassthroughSocket {
    fn connect(
        &self,
        request: SocketRequest,
    ) -> BoxFuture<'_, Result<UpstreamSocket, UpstreamFault>> {
        self.dialer.dial(DialRequest {
            url: request.url,
            headers: request.headers,
            credential_query: request.credential_query,
            scope: request.scope,
            max_message_bytes: request.max_message_bytes,
        })
    }
}
