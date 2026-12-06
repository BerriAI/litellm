//! The single registry of license-controlled capabilities (§8.17.4 table C).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FeatureId {
    SamlSso,
    OrgIdp,
    Scim,
    JwtAuth,
    JwtKeyMapping,
    Oauth2Introspection,
    CustomSsoWebhook,
    McpIdpTokenExchange,
    ScopedIpAllowlist,
    KeyRouteAcl,
    EnforcedParams,
    KeyDurationPolicy,
    PassthroughRouteAcl,
    CustomPublicRoutes,
    GuardrailOptOut,
    GuardrailDynamicParams,
    ScopedGuardrails,
    ScopedPolicies,
    ScopedPrompts,
    EntGuardrailLlamaGuard,
    EntGuardrailLlmGuard,
    EntGuardrailSecretDetection,
    EntGuardrailBannedKeywords,
    EntGuardrailOpenaiModeration,
    EntGuardrailGoogleTextModeration,
    TeamMetadataValidationHook,
    ScopedCallbacks,
    CallbackGcsBucket,
    CallbackAzureBlob,
    CallbackGcsPubsub,
    AlertPagerduty,
    AlertEmailSendgrid,
    AlertEmailResend,
    /// The SMTP event mails (invitation, key created, key rotated; ruling 74).
    EmailEvents,
    RequestCallbackOverride,
    PriorityReservation,
    EmailBranding,
    UiCustomization,
    AutoRouter,
    Projects,
    WorkerRegistry,
    AdminMcp,
    ConsoleAdminAssistant,
}

persisted_names!(FeatureId, id, {
    SamlSso => "saml_sso",
    OrgIdp => "org_idp",
    Scim => "scim",
    JwtAuth => "jwt_auth",
    JwtKeyMapping => "jwt_key_mapping",
    Oauth2Introspection => "oauth2_introspection",
    CustomSsoWebhook => "custom_sso_webhook",
    McpIdpTokenExchange => "mcp_idp_token_exchange",
    ScopedIpAllowlist => "scoped_ip_allowlist",
    KeyRouteAcl => "key_route_acl",
    EnforcedParams => "enforced_params",
    KeyDurationPolicy => "key_duration_policy",
    PassthroughRouteAcl => "passthrough_route_acl",
    CustomPublicRoutes => "custom_public_routes",
    GuardrailOptOut => "guardrail_opt_out",
    GuardrailDynamicParams => "guardrail_dynamic_params",
    ScopedGuardrails => "scoped_guardrails",
    ScopedPolicies => "scoped_policies",
    ScopedPrompts => "scoped_prompts",
    EntGuardrailLlamaGuard => "ent_guardrail.llama_guard",
    EntGuardrailLlmGuard => "ent_guardrail.llm_guard",
    EntGuardrailSecretDetection => "ent_guardrail.secret_detection",
    EntGuardrailBannedKeywords => "ent_guardrail.banned_keywords",
    EntGuardrailOpenaiModeration => "ent_guardrail.openai_moderation",
    EntGuardrailGoogleTextModeration => "ent_guardrail.google_text_moderation",
    TeamMetadataValidationHook => "team_metadata_validation_hook",
    ScopedCallbacks => "scoped_callbacks",
    CallbackGcsBucket => "callback.gcs_bucket",
    CallbackAzureBlob => "callback.azure_blob",
    CallbackGcsPubsub => "callback.gcs_pubsub",
    AlertPagerduty => "alert.pagerduty",
    AlertEmailSendgrid => "alert.email_sendgrid",
    AlertEmailResend => "alert.email_resend",
    EmailEvents => "email_events",
    RequestCallbackOverride => "request_callback_override",
    PriorityReservation => "priority_reservation",
    EmailBranding => "email_branding",
    UiCustomization => "ui_customization",
    AutoRouter => "auto_router",
    Projects => "projects",
    WorkerRegistry => "worker_registry",
    AdminMcp => "admin_mcp",
    ConsoleAdminAssistant => "console_admin_assistant",
});

/// What happens at runtime (and which writes are refused) when a feature is not licensed (§8.17.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnlicensedBehavior {
    BlockRequest,
    DenyNewConfig,
    SkipWithAlert,
}

/// Where a feature's configuration can be mounted (§8.17.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureScope {
    Platform,
    PlatformOrOrg,
    Scoped,
    Request,
}

impl FeatureId {
    pub const COUNT: usize = 43;

    pub const ALL: [FeatureId; Self::COUNT] = [
        Self::SamlSso,
        Self::OrgIdp,
        Self::Scim,
        Self::JwtAuth,
        Self::JwtKeyMapping,
        Self::Oauth2Introspection,
        Self::CustomSsoWebhook,
        Self::McpIdpTokenExchange,
        Self::ScopedIpAllowlist,
        Self::KeyRouteAcl,
        Self::EnforcedParams,
        Self::KeyDurationPolicy,
        Self::PassthroughRouteAcl,
        Self::CustomPublicRoutes,
        Self::GuardrailOptOut,
        Self::GuardrailDynamicParams,
        Self::ScopedGuardrails,
        Self::ScopedPolicies,
        Self::ScopedPrompts,
        Self::EntGuardrailLlamaGuard,
        Self::EntGuardrailLlmGuard,
        Self::EntGuardrailSecretDetection,
        Self::EntGuardrailBannedKeywords,
        Self::EntGuardrailOpenaiModeration,
        Self::EntGuardrailGoogleTextModeration,
        Self::TeamMetadataValidationHook,
        Self::ScopedCallbacks,
        Self::CallbackGcsBucket,
        Self::CallbackAzureBlob,
        Self::CallbackGcsPubsub,
        Self::AlertPagerduty,
        Self::AlertEmailSendgrid,
        Self::AlertEmailResend,
        Self::EmailEvents,
        Self::RequestCallbackOverride,
        Self::PriorityReservation,
        Self::EmailBranding,
        Self::UiCustomization,
        Self::AutoRouter,
        Self::Projects,
        Self::WorkerRegistry,
        Self::AdminMcp,
        Self::ConsoleAdminAssistant,
    ];

    pub fn behavior(self) -> UnlicensedBehavior {
        match self {
            Self::SamlSso
            | Self::OrgIdp
            | Self::Scim
            | Self::JwtAuth
            | Self::JwtKeyMapping
            | Self::Oauth2Introspection
            | Self::CustomSsoWebhook
            | Self::McpIdpTokenExchange
            | Self::ScopedGuardrails
            | Self::ScopedPolicies
            | Self::ScopedPrompts
            | Self::EntGuardrailLlamaGuard
            | Self::EntGuardrailLlmGuard
            | Self::EntGuardrailSecretDetection
            | Self::EntGuardrailBannedKeywords
            | Self::EntGuardrailOpenaiModeration
            | Self::EntGuardrailGoogleTextModeration
            | Self::TeamMetadataValidationHook
            | Self::AdminMcp => UnlicensedBehavior::BlockRequest,
            Self::ScopedIpAllowlist
            | Self::KeyRouteAcl
            | Self::EnforcedParams
            | Self::KeyDurationPolicy
            | Self::PassthroughRouteAcl
            | Self::AutoRouter
            | Self::Projects
            | Self::WorkerRegistry => UnlicensedBehavior::DenyNewConfig,
            Self::CustomPublicRoutes
            | Self::GuardrailOptOut
            | Self::GuardrailDynamicParams
            | Self::ScopedCallbacks
            | Self::CallbackGcsBucket
            | Self::CallbackAzureBlob
            | Self::CallbackGcsPubsub
            | Self::AlertPagerduty
            | Self::AlertEmailSendgrid
            | Self::AlertEmailResend
            | Self::EmailEvents
            | Self::RequestCallbackOverride
            | Self::PriorityReservation
            | Self::EmailBranding
            | Self::UiCustomization
            | Self::ConsoleAdminAssistant => UnlicensedBehavior::SkipWithAlert,
        }
    }

    /// Licensed prerequisite. Conditions such as "at least one SSO" are configuration
    /// preconditions checked by the use case that owns the configuration, not entitlements.
    pub fn requires(self) -> Option<FeatureId> {
        match self {
            Self::JwtKeyMapping => Some(Self::JwtAuth),
            _ => None,
        }
    }

    pub fn scope(self) -> FeatureScope {
        match self {
            Self::Oauth2Introspection
            | Self::CustomSsoWebhook
            | Self::CustomPublicRoutes
            | Self::WorkerRegistry
            | Self::AdminMcp
            | Self::UiCustomization
            | Self::EmailBranding
            | Self::ConsoleAdminAssistant
            | Self::CallbackGcsBucket
            | Self::CallbackAzureBlob
            | Self::CallbackGcsPubsub
            | Self::AlertPagerduty
            | Self::AlertEmailSendgrid
            | Self::AlertEmailResend
            | Self::EmailEvents => FeatureScope::Platform,
            Self::SamlSso
            | Self::OrgIdp
            | Self::Scim
            | Self::JwtAuth
            | Self::JwtKeyMapping
            | Self::EntGuardrailLlamaGuard
            | Self::EntGuardrailLlmGuard
            | Self::EntGuardrailSecretDetection
            | Self::EntGuardrailBannedKeywords
            | Self::EntGuardrailOpenaiModeration
            | Self::EntGuardrailGoogleTextModeration
            | Self::AutoRouter
            | Self::Projects
            | Self::TeamMetadataValidationHook => FeatureScope::PlatformOrOrg,
            Self::ScopedIpAllowlist
            | Self::KeyRouteAcl
            | Self::EnforcedParams
            | Self::KeyDurationPolicy
            | Self::PassthroughRouteAcl
            | Self::GuardrailOptOut
            | Self::ScopedGuardrails
            | Self::ScopedPolicies
            | Self::ScopedPrompts
            | Self::ScopedCallbacks
            | Self::PriorityReservation => FeatureScope::Scoped,
            Self::GuardrailDynamicParams
            | Self::RequestCallbackOverride
            | Self::McpIdpTokenExchange => FeatureScope::Request,
        }
    }

    fn bit(self) -> u64 {
        1 << (self as u32)
    }
}

/// Bitset over [`FeatureId`] (one bit per variant, in declaration order).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FeatureSet(u64);

impl FeatureSet {
    pub fn empty() -> FeatureSet {
        FeatureSet(0)
    }

    pub fn all() -> FeatureSet {
        FeatureSet((1 << FeatureId::COUNT) - 1)
    }

    pub fn insert(&mut self, f: FeatureId) {
        self.0 |= f.bit();
    }

    pub fn contains(&self, f: FeatureId) -> bool {
        self.0 & f.bit() != 0
    }

    pub fn iter(&self) -> impl Iterator<Item = FeatureId> + '_ {
        FeatureId::ALL.into_iter().filter(|f| self.contains(*f))
    }
}
