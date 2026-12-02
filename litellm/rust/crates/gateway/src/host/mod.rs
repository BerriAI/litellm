//! The gateway's answers to router-core's hostcalls, so it routes with no Python behind it, the
//! Rust counterpart of python-bridge's `PythonRouterHost`. [`RustBootHost`] answers the
//! deployment build at boot, and [`RustHost`] one inference call: router-core's hostcalls
//! through [`RustRouterHost`], and the callback hooks through the [`Callbacks`] it holds.

pub mod auth;
mod boot;
mod capacity;
mod free;
mod model_info;
pub(crate) mod precall;
mod router;
mod spend_log;

#[cfg(test)]
pub(crate) use auth::Key;
pub use auth::RustRows;
pub use boot::RustBootHost;
pub use capacity::RustCapacityHost;
pub use free::FreeModels;
pub use precall::ContextWindows;
pub use router::RustRouterHost;
pub use spend_log::{Rows, RustSpendLogHost};

use std::{collections::BTreeSet, sync::Arc};

use litellm_gateway_auth::Authenticated;
use litellm_gateway_auth_core::{
    authz::Layer,
    body::{self, Credentials},
};
use litellm_gateway_inference::routing::{Host, RouteAttempt};
use tokio::sync::OnceCell;

use crate::{
    Gateway, callbacks,
    callbacks::{Callbacks, model_budget::ModelBudget},
};

/// The host the gateway's routes are served through, over each deployment's context window as
/// read at boot.
#[derive(Clone, Default)]
pub struct RustHost {
    callbacks: Arc<Callbacks>,
    windows: Arc<ContextWindows>,
    pub(crate) model_budget: Option<Arc<ModelBudget>>,
}

impl RustHost {
    pub fn new(callbacks: Arc<Callbacks>, windows: Arc<ContextWindows>) -> Self {
        Self {
            callbacks,
            windows,
            model_budget: None,
        }
    }

    pub(crate) fn with_model_budget(mut self, model_budget: Option<Arc<ModelBudget>>) -> Self {
        self.model_budget = model_budget;
        self
    }
}

impl Host for RustHost {
    type RouterHost<'a, A: RouteAttempt + 'a> = RustRouterHost<'a, A>;
    type Hooks = callbacks::Call;
    type Rows = RustRows;

    fn layers<'a>(&self, identity: &'a Authenticated<RustRows>) -> impl Iterator<Item = Layer<'a>> {
        auth::layers(identity)
    }

    fn allowed_models(&self, identity: &Authenticated<RustRows>) -> Vec<String> {
        auth::allowed_models(identity)
    }

    async fn find_credentials(
        &self,
        names: &BTreeSet<String>,
    ) -> Result<Credentials, litellm_gateway_auth_core::Error> {
        body::find_credentials(&auth::RustAuthHost::credential_store(), names).await
    }

    fn hooks(&self, identity: &Authenticated<RustRows>) -> callbacks::Call {
        self.callbacks.begin(identity)
    }

    fn router_host<'a, A: RouteAttempt>(
        &'a self,
        gateway: &'a Gateway,
        identity: &'a Authenticated<RustRows>,
        route: &'a A,
    ) -> RustRouterHost<'a, A> {
        RustRouterHost {
            gateway,
            identity,
            route,
            prompt: route.prompt(),
            windows: &self.windows,
            model_budget: self.model_budget.as_deref(),
            prompt_tokens: OnceCell::new(),
        }
    }
}
