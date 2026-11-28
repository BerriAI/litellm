//! The prompts a team is bound to (design §8.23.1): who may change the binding, what the license
//! gate says about it, and what the audit holds.

use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, TeamId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::GatedConfig;
use litellm_domain::platform::limits::MAX_BOUND_PROMPTS;
use litellm_domain::platform::prompt::template::valid_name;
use litellm_ports::clock::IdGen;
use litellm_ports::license::LicenseRepo;
use litellm_ports::platform::{PromptBindingRepo, PromptRepoError, TeamBinding};
use litellm_ports::tenancy::Actor;

use crate::admin::tenancy::audit_entry;
use crate::license::{Gate, GatedObject, LicenseError};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BindingError {
    #[error("not found")]
    NotFound,
    #[error("not permitted")]
    Forbidden,
    #[error("a prompt name is not valid, or too many are listed")]
    Invalid,
    #[error("the feature {feature:?} needs a license")]
    LicenseRequired { feature: FeatureId },
    #[error("the binding changed since it was read")]
    Conflict,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<PromptRepoError> for BindingError {
    fn from(error: PromptRepoError) -> BindingError {
        match error {
            PromptRepoError::NotFound => BindingError::NotFound,
            PromptRepoError::VersionConflict => BindingError::Conflict,
            other => {
                tracing::error!(event = "prompt_binding_store_failed", detail = %other);
                BindingError::Unavailable
            }
        }
    }
}

pub struct PromptBindings<R, L, G> {
    repo: R,
    gate: Gate<L, G>,
    ids: G,
}

fn decision(actor: &Actor, action: Action, target: &Target) -> bool {
    matches!(authorize(&actor.subject, &action, target), Decision::Allow)
}

impl<R, L, G> PromptBindings<R, L, G>
where
    R: PromptBindingRepo,
    L: LicenseRepo + 'static,
    G: IdGen + 'static,
{
    pub fn new(repo: R, gate: Gate<L, G>, ids: G) -> PromptBindings<R, L, G> {
        PromptBindings { repo, gate, ids }
    }

    async fn load(
        &self,
        actor: &Actor,
        team: TeamId,
    ) -> Result<(TeamBinding, Target), BindingError> {
        let binding = self
            .repo
            .team_binding(team)
            .await?
            .ok_or(BindingError::NotFound)?;
        let target = Target {
            org: Some(binding.org),
            team: Some(team),
            ..Target::default()
        };
        if !decision(actor, Action::Read(AdminResource::Teams), &target) {
            return Err(BindingError::NotFound);
        }
        Ok((binding, target))
    }

    /// The prompt names `team` is bound to.
    pub async fn get(&self, actor: &Actor, team: TeamId) -> Result<Vec<String>, BindingError> {
        Ok(self.load(actor, team).await?.0.allowed_prompts)
    }

    /// Replaces the binding of `team`. Binding the first prompts or listing more than before needs
    /// the `scoped_prompts` license; narrowing and clearing never do.
    pub async fn set(
        &self,
        actor: &Actor,
        team: TeamId,
        names: Vec<String>,
    ) -> Result<(), BindingError> {
        let (current, target) = self.load(actor, team).await?;
        if !decision(actor, Action::Write(AdminResource::Teams), &target) {
            return Err(BindingError::Forbidden);
        }
        let mut names = names;
        names.sort();
        names.dedup();
        if names.len() > MAX_BOUND_PROMPTS || names.iter().any(|name| !valid_name(name)) {
            return Err(BindingError::Invalid);
        }
        let as_config = |list: &[String]| {
            (!list.is_empty()).then(|| GatedConfig::Names(list.iter().cloned().collect()))
        };
        let object = GatedObject {
            kind: "team",
            id: team.to_string(),
            org: Some(current.org),
        };
        self.gate
            .check_write(
                actor,
                FeatureId::ScopedPrompts,
                as_config(&current.allowed_prompts).as_ref(),
                as_config(&names).as_ref(),
                &object,
            )
            .await
            .map_err(|error| match error {
                LicenseError::LicenseRequired { feature } => {
                    BindingError::LicenseRequired { feature }
                }
                other => {
                    tracing::error!(event = "prompt_binding_gate_failed", detail = %other);
                    BindingError::Unavailable
                }
            })?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        Ok(self
            .repo
            .set_team_binding(&audit, team, &current.allowed_prompts, &names)
            .await?)
    }
}
