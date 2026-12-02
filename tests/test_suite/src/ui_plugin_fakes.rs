//! Stand-ins for the ports of the UI plugin proxy that the app and HTTP tests share: the key
//! store, the egress and the key ring. The use cases and the registry are the real ones.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use litellm_domain::ids::CredentialId;
use litellm_ports::secrets::{EnvelopeError, SubkeyPurpose, SubkeySource};
use litellm_ports::ui_plugins::{
    PluginKeyError, PluginKeys, PluginUpstream, UpstreamCall, UpstreamFault, UpstreamReply,
};
use litellm_util::secret::SecretValue;
use zeroize::Zeroizing;

#[derive(Clone, Default)]
pub struct MemKeys(pub Arc<Mutex<HashMap<CredentialId, String>>>);

impl PluginKeys for MemKeys {
    async fn open(&self, credential: CredentialId) -> Result<SecretValue, PluginKeyError> {
        self.0
            .lock()
            .unwrap()
            .get(&credential)
            .map(|key| SecretValue::new(key.clone()))
            .ok_or(PluginKeyError::Unusable)
    }
}

/// What the egress was asked to send, with the key shown only for the assertion.
#[derive(Debug, Clone, PartialEq)]
pub struct Sent {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub bearer: Option<String>,
    pub body: Bytes,
}

#[derive(Clone, Default)]
pub struct ScriptedUpstream {
    pub next: Arc<Mutex<Option<Result<UpstreamReply, UpstreamFault>>>>,
    pub sent: Arc<Mutex<Vec<Sent>>>,
}

impl PluginUpstream for ScriptedUpstream {
    async fn call(&self, call: UpstreamCall) -> Result<UpstreamReply, UpstreamFault> {
        self.sent.lock().unwrap().push(Sent {
            method: call.method,
            url: call.url.to_string(),
            headers: call.headers,
            bearer: call.bearer.map(|key| key.expose().to_owned()),
            body: call.body,
        });
        self.next
            .lock()
            .unwrap()
            .take()
            .unwrap_or(Ok(UpstreamReply {
                status: 200,
                headers: Vec::new(),
                body: Bytes::new(),
            }))
    }
}

pub struct Ring;

impl SubkeySource for Ring {
    fn subkeys(&self, purpose: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>>, EnvelopeError> {
        assert_eq!(purpose, SubkeyPurpose::UiPluginToken);
        Ok(vec![Zeroizing::new([7_u8; 32])])
    }
}
