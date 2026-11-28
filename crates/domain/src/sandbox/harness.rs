//! Harness kinds, their capability matrix and the precheck of a session request (design §8.23.6).
//! The matrix is the one of the reference runtime (`litellm/harness/runtime.py`, the per harness
//! `Capabilities` of `litellm/llms/*/harness/transformation.py`).

use std::fmt;
use std::str::FromStr;

macro_rules! text_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident => $text:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name {
            $($variant),+
        }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),+];

            pub fn as_str(&self) -> &'static str {
                match self {
                    $($name::$variant => $text),+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl FromStr for $name {
            type Err = ();

            fn from_str(text: &str) -> Result<$name, ()> {
                match text {
                    $($text => Ok($name::$variant),)+
                    _ => Err(()),
                }
            }
        }
    };
}

text_enum!(Harness {
    ClaudeCode => "claude_code",
    Codex => "codex",
    Opencode => "opencode",
    Pi => "pi",
    Deepagents => "deepagents",
    ToolLoop => "tool_loop",
});

text_enum!(Permission {
    ReadOnly => "read-only",
    Ask => "ask",
    Edit => "edit",
    Full => "full",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capabilities {
    pub structured_output: bool,
    pub tool_approval: bool,
    pub tool_filtering: bool,
    pub history: bool,
    pub custom_tools: bool,
    pub skills: bool,
    pub resume: bool,
    pub permission_modes: &'static [Permission],
}

impl Capabilities {
    pub fn allows(&self, permission: Permission) -> bool {
        self.permission_modes.contains(&permission)
    }
}

impl Harness {
    pub fn capabilities(&self) -> Capabilities {
        use Permission::{Ask, Edit, Full, ReadOnly};
        match self {
            Harness::ClaudeCode | Harness::Opencode | Harness::Pi => Capabilities {
                structured_output: true,
                tool_approval: false,
                tool_filtering: true,
                history: false,
                custom_tools: false,
                skills: true,
                resume: true,
                permission_modes: &[ReadOnly, Edit, Full],
            },
            Harness::Codex => Capabilities {
                structured_output: true,
                tool_approval: false,
                tool_filtering: false,
                history: false,
                custom_tools: false,
                skills: true,
                resume: true,
                permission_modes: &[ReadOnly, Full],
            },
            Harness::Deepagents => Capabilities {
                structured_output: true,
                tool_approval: true,
                tool_filtering: true,
                history: true,
                custom_tools: true,
                skills: true,
                resume: true,
                permission_modes: &[ReadOnly, Ask, Edit, Full],
            },
            Harness::ToolLoop => Capabilities {
                structured_output: true,
                tool_approval: true,
                tool_filtering: false,
                history: true,
                custom_tools: true,
                skills: false,
                resume: false,
                permission_modes: &[Ask, Full],
            },
        }
    }
}

/// What a session create asks for, as far as the precheck reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionRequest {
    pub harness: Harness,
    pub permissions: Permission,
    pub max_turns: Option<u32>,
    pub timeout_seconds: Option<u32>,
    pub structured_output: bool,
    pub custom_tools: bool,
    pub skills: bool,
    pub disable_tools: bool,
    pub resume: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PrecheckError {
    #[error("max_turns must be at least 1")]
    MaxTurnsBelowOne,
    #[error("timeout_s must be greater than 0")]
    TimeoutNotPositive,
    #[error("{harness} does not support permissions={permission}")]
    PermissionUnsupported {
        harness: Harness,
        permission: Permission,
    },
    #[error("{0} does not support structured output")]
    StructuredOutputUnsupported(Harness),
    #[error("{0} does not support custom tools")]
    CustomToolsUnsupported(Harness),
    #[error("{0} does not support skills")]
    SkillsUnsupported(Harness),
    #[error("{0} does not support disabling tools")]
    ToolFilteringUnsupported(Harness),
    #[error("{0} does not support resume")]
    ResumeUnsupported(Harness),
}

/// Raises before anything starts when the request cannot be served: the basic value checks first,
/// then the capability matrix of the harness.
pub fn precheck(request: &SessionRequest, caps: &Capabilities) -> Result<(), PrecheckError> {
    let harness = request.harness;
    if request.max_turns == Some(0) {
        return Err(PrecheckError::MaxTurnsBelowOne);
    }
    if request.timeout_seconds == Some(0) {
        return Err(PrecheckError::TimeoutNotPositive);
    }
    if !caps.allows(request.permissions) {
        return Err(PrecheckError::PermissionUnsupported {
            harness,
            permission: request.permissions,
        });
    }
    let unsupported = [
        (
            request.structured_output && !caps.structured_output,
            PrecheckError::StructuredOutputUnsupported(harness),
        ),
        (
            request.custom_tools && !caps.custom_tools,
            PrecheckError::CustomToolsUnsupported(harness),
        ),
        (
            request.skills && !caps.skills,
            PrecheckError::SkillsUnsupported(harness),
        ),
        (
            request.disable_tools && !caps.tool_filtering,
            PrecheckError::ToolFilteringUnsupported(harness),
        ),
        (
            request.resume && !caps.resume,
            PrecheckError::ResumeUnsupported(harness),
        ),
    ];
    match unsupported.into_iter().find(|(refused, _)| *refused) {
        Some((_, error)) => Err(error),
        None => Ok(()),
    }
}
