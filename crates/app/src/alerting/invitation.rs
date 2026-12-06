//! Invitation mail (design §8.23.23): the link goes through the platform mail sender straight
//! from the caller's stack. It is never written to the outbox, the event log or the delivery
//! log, and every refusal fails the invitation instead of dropping it. The mail is an event mail
//! and needs the `email_events` license feature ([用户裁定 2026-12-06：ruling 74]); without it no
//! mail is sent and the invitation fails.

use std::sync::Arc;

use litellm_domain::license::feature::FeatureId;
use litellm_ports::alerting::{EmailEventSettings, EmailSender, Mail, address_sha256};
use litellm_ports::identity::{DeliveryError, InvitationDelivery};
use litellm_util::secret::SecretValue;

use crate::license::{RuntimeDecision, RuntimeGate};

pub const INVITATION_EVENT: &str = super::email_events::USER_INVITED;

const SUBJECT: &str = "You have been invited";

pub struct EmailInvitationDelivery<S: EmailSender> {
    sender: S,
    settings: Arc<dyn EmailEventSettings>,
    gate: Arc<dyn RuntimeGate>,
}

impl<S: EmailSender> EmailInvitationDelivery<S> {
    pub fn new(
        sender: S,
        settings: Arc<dyn EmailEventSettings>,
        gate: Arc<dyn RuntimeGate>,
    ) -> EmailInvitationDelivery<S> {
        EmailInvitationDelivery {
            sender,
            settings,
            gate,
        }
    }
}

fn failed(reason: &str) -> DeliveryError {
    DeliveryError::Failed(reason.to_owned())
}

impl<S: EmailSender> InvitationDelivery for EmailInvitationDelivery<S> {
    async fn deliver(&self, email: &str, link: SecretValue) -> Result<(), DeliveryError> {
        if self.gate.runtime(FeatureId::EmailEvents, "platform") != RuntimeDecision::Allowed {
            tracing::info!(
                template = INVITATION_EVENT,
                feature = FeatureId::EmailEvents.id(),
                reason = super::channels::EMAIL_EVENTS_UNLICENSED,
                "invitation mail not sent: the license does not grant the feature"
            );
            return Err(failed(
                "the invitation mail needs the email_events license feature",
            ));
        }
        let enabled = self
            .settings
            .enabled(None, INVITATION_EVENT)
            .await
            .map_err(|error| {
                tracing::warn!(%error, "email event settings could not be read");
                failed("email settings are unavailable")
            })?;
        if !enabled {
            return Err(failed("the invitation mail is switched off"));
        }
        let mail = Mail {
            to: vec![email.to_owned()],
            subject: SUBJECT.to_owned(),
            body: format!(
                "You have been invited. Open this link to accept:\n\n{}\n",
                link.expose()
            ),
        };
        self.sender
            .send(mail)
            .await
            .map_err(|error| failed(&error.to_string()))?;
        tracing::info!(
            recipient_sha256 = %address_sha256(email),
            template = INVITATION_EVENT,
            "invitation mail sent"
        );
        Ok(())
    }
}
