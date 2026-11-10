//! Id translation between the gateway's resource ids and one deployment's provider ids (design
//! §8.18.7.3). It only knows the resources of its request set, which were authorized for the
//! caller, so an id the caller does not own translates to nothing in either direction.

use litellm_domain::managed::ManagedId;
use litellm_ports::provider::ProviderResourceRef;
use serde_json::Value;

/// A client id that is not one of the request's own resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the id is not a resource of this request")]
pub struct RewriteError;

#[derive(Debug, Clone)]
pub struct IdRewriter {
    entries: Vec<(ManagedId, ProviderResourceRef)>,
}

impl IdRewriter {
    pub(super) fn new(entries: impl IntoIterator<Item = (ManagedId, ProviderResourceRef)>) -> Self {
        IdRewriter {
            entries: entries.into_iter().collect(),
        }
    }

    /// The provider id of the gateway id `client_id`; an id that is not in the set (another
    /// tenant's, forged, or already a provider id) is refused, never passed through.
    pub fn to_provider(&self, client_id: &str) -> Result<&ProviderResourceRef, RewriteError> {
        self.entries
            .iter()
            .find(|(gateway, _)| gateway.as_str() == client_id)
            .map(|(_, provider)| provider)
            .ok_or(RewriteError)
    }

    /// The gateway id of the provider id `provider_id`, when it is one of the set.
    pub fn to_gateway(&self, provider_id: &str) -> Option<&ManagedId> {
        self.entries
            .iter()
            .find(|(_, provider)| provider.expose() == provider_id)
            .map(|(gateway, _)| gateway)
    }

    /// Rewrites the gateway ids a request body carries in `id_fields` (and in any string of those
    /// fields' arrays) to provider ids. One id that is not of the set fails the whole request.
    pub fn rewrite_request(
        &self,
        value: &mut Value,
        id_fields: &[&str],
    ) -> Result<(), RewriteError> {
        match value {
            Value::Object(map) => {
                for (key, child) in map.iter_mut() {
                    if id_fields.contains(&key.as_str()) {
                        self.request_ids(child)?;
                    } else {
                        self.rewrite_request(child, id_fields)?;
                    }
                }
                Ok(())
            }
            Value::Array(items) => items
                .iter_mut()
                .try_for_each(|item| self.rewrite_request(item, id_fields)),
            _ => Ok(()),
        }
    }

    fn request_ids(&self, value: &mut Value) -> Result<(), RewriteError> {
        match value {
            Value::String(id) => {
                let provider = self.to_provider(id)?.expose().to_owned();
                *id = provider;
                Ok(())
            }
            Value::Array(items) => items.iter_mut().try_for_each(|item| self.request_ids(item)),
            Value::Null => Ok(()),
            _ => Err(RewriteError),
        }
    }

    /// Rewrites the provider ids of a response to gateway ids. A string equal to a provider id
    /// of the set becomes its gateway id wherever it is. In `id_fields` a provider id that is not
    /// of the set is withheld (`null`) and counted: an upstream id never reaches the client.
    pub fn rewrite_response(&self, value: &mut Value, id_fields: &[&str]) -> usize {
        match value {
            Value::String(text) => {
                if let Some(gateway) = self.to_gateway(text) {
                    *text = gateway.to_string();
                }
                0
            }
            Value::Array(items) => items
                .iter_mut()
                .map(|item| self.rewrite_response(item, id_fields))
                .sum(),
            Value::Object(map) => map
                .iter_mut()
                .map(|(key, child)| {
                    if id_fields.contains(&key.as_str()) {
                        self.response_ids(child)
                    } else {
                        self.rewrite_response(child, id_fields)
                    }
                })
                .sum(),
            _ => 0,
        }
    }

    fn response_ids(&self, value: &mut Value) -> usize {
        match value {
            Value::String(text) => match self.to_gateway(text) {
                Some(gateway) => {
                    *text = gateway.to_string();
                    0
                }
                None => {
                    tracing::warn!(event = "unknown_provider_resource_id_withheld");
                    *value = Value::Null;
                    1
                }
            },
            Value::Array(items) => items.iter_mut().map(|item| self.response_ids(item)).sum(),
            _ => 0,
        }
    }
}
