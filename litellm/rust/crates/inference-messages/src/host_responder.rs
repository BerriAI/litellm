use futures_util::future::BoxFuture;

use crate::Error;

pub trait HostResponder: Send + Sync {
    fn respond(&self, stream: bool) -> BoxFuture<'_, Result<(), Error>>;

    fn intercept(&self, stream: bool) -> BoxFuture<'_, Result<bool, Error>> {
        Box::pin(async move { self.respond(stream).await.map(|()| true) })
    }
}
