//! `prometheus_system`'s `self` service: each HTTP exchange a route makes with a provider counts
//! one success with how long it took, failed or not, as Python's timed `AsyncHTTPHandler.post`
//! records `ServiceTypes.LITELLM` from a `finally`.

use std::{sync::Arc, time::Duration};

use litellm_callbacks_prometheus::services::{Service, ServiceCall, ServiceOutcome, Services};
use litellm_inference::outbound::ExchangeObserver;

pub(crate) struct ProviderCalls {
    services: Arc<Services>,
}

impl ProviderCalls {
    pub(crate) fn new(services: Arc<Services>) -> Self {
        Self { services }
    }
}

impl ExchangeObserver for ProviderCalls {
    fn exchanged(&self, took: Duration) {
        let call = ServiceCall {
            service: Service::Provider,
            duration: took,
            outcome: ServiceOutcome::Succeeded,
        };
        if let Err(error) = self.services.record(&call) {
            tracing::warn!(service = ?call.service, %error, "recording a service call failed");
        }
    }
}
