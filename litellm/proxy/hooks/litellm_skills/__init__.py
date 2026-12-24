"""
LiteLLM Skills Hook - Proxy integration for skills

This module provides the CustomLogger hook for skills processing.
The actual skill logic is in litellm/llms/litellm_proxy/skills/.

Usage:
    from litellm.proxy.hooks.litellm_skills import SkillsInjectionHook

    # Register hook in proxy
    litellm.callbacks.append(SkillsInjectionHook())
"""

# Re-export from the SDK location for convenience
from litellm.llms.litellm_proxy.skills import (
    LiteLLMInternalTools,
    SkillPromptInjectionHandler,
    SkillsSandboxExecutor,
    get_litellm_code_execution_tool,
)
from litellm.proxy.hooks.litellm_skills.main import SkillsInjectionHook

__all__ = [
    "LiteLLMInternalTools",
    "SkillPromptInjectionHandler",
    "SkillsInjectionHook",
    "SkillsSandboxExecutor",
    "get_litellm_code_execution_tool",
]
