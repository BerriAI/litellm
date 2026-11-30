//! Invitation mail (design §8.23.23): the link goes through the platform mail sender straight
//! from the caller's stack. It is never written to the outbox, the event log or the delivery
//! log, and every refusal fails the invitation instead of dropping it.

use std::sync::Arc;

use litellm_ports::alerting::{EmailEventSettings, EmailSender, Mail, address_sha256};
use litellm_ports::identity::{DeliveryError, InvitationDelivery};
use litellm_util::secret::SecretValue;

pub const INVITATION_EVENT: &str = super::email_events::USER_INVITED;

const SUBJECT: &str = "You have been invited";

pub struct EmailInvitationDelivery<S: EmailSender> {
    sender: S,
    settings: Arc<dyn EmailEventSettings>,
}

impl<S: EmailSender> EmailInvitationDelivery<S> {
    pub fn new(sender: S, settings: Arc<dyn EmailEventSettings>) -> EmailInvitationDelivery<S> {
        EmailInvitationDelivery { sender, settings }
    }
}

fn failed(reason: &str) -> DeliveryError {
    DeliveryError::Failed(reason.to_owned())
}

impl<S: EmailSender> InvitationDelivery for EmailInvitationDelivery<S> {
    async fn deliver(&self, email: &str, link: SecretValue) -> Result<(), DeliveryError> {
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
