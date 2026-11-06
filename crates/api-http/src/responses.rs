//! The Responses routes (design §8.15, §8.18.4): creation and continuation. The read side and the
//! background controls join them in the tasks that serve them.

use std::sync::Arc;

use axum::Router;
use litellm_app::identity::api_auth::ApiAuthentication;
use litellm_app::inference::ResponsesEndpoint;

use crate::error::ErrorProtocol;
use crate::inference::{Http, call_route};

pub(crate) fn routes<A: ApiAuthentication + 'static>() -> Router<Arc<Http<A>>> {
    Router::new()
        .route(
            "/v1/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/v1/responses"),
        )
        .route(
            "/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/responses"),
        )
        .route(
            "/openai/v1/responses",
            call_route::<ResponsesEndpoint, A>(ErrorProtocol::OpenAi, "/openai/v1/responses"),
        )
}
