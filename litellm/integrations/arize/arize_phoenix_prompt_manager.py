"""
Arize Phoenix prompt manager that integrates with LiteLLM's prompt management system.
Fetches prompt versions from Arize Phoenix and provides workspace-based access control.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Protocol, cast

from typing_extensions import ReadOnly, TypedDict

from litellm.integrations.custom_prompt_management import CustomPromptManagement
from litellm.integrations.prompt_management_base import (
    PromptManagementBase,
    PromptManagementClient,
)
from litellm.litellm_core_utils.core_helpers import (
    iter_items,
    json_contains,
    require_attributes,
    require_get,
    subscript,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.utils import StandardCallbackDynamicParams

from .arize_phoenix_client import ArizePhoenixClient


class ArizePhoenixContentPart(TypedDict, total=False):
    type: ReadOnly[str]
    text: ReadOnly[str]


class ArizePhoenixTemplateMessage(TypedDict, total=False):
    role: ReadOnly[str]
    content: ReadOnly[Sequence[ArizePhoenixContentPart]]


class ArizePhoenixTemplateBody(TypedDict, total=False):
    messages: ReadOnly[Sequence[ArizePhoenixTemplateMessage]]


class ArizePhoenixPromptMetadata(TypedDict):
    model_name: ReadOnly[object]
    model_provider: ReadOnly[object]
    description: ReadOnly[object]
    template_type: ReadOnly[object]
    template_format: ReadOnly[object]
    invocation_parameters: ReadOnly[object]
    temperature: ReadOnly[object]
    max_tokens: ReadOnly[object]


class _SupportsItems(Protocol):
    def items(self) -> Iterable[tuple[str, object]]: ...


def _provider_params_of(invocation_params: object) -> object:
    if json_contains(invocation_params, "openai"):
        return subscript(invocation_params, "openai")
    if json_contains(invocation_params, "anthropic"):
        return subscript(invocation_params, "anthropic")
    for _, value in require_attributes(invocation_params, _SupportsItems, "items").items():
        if isinstance(value, dict):
            return value
    return {}


class ArizePhoenixPromptTemplate:
    """
    Represents a prompt template loaded from Arize Phoenix.
    """

    def __init__(
        self,
        template_id: str,
        messages: object,
        metadata: ArizePhoenixPromptMetadata,
        model: str | None = None,
    ) -> None:
        self.template_id = template_id
        self.messages = messages
        self.metadata = metadata
        self.model = model or metadata.get("model_name")
        self.model_provider = metadata.get("model_provider")
        self.temperature = metadata.get("temperature")
        self.max_tokens = metadata.get("max_tokens")
        self.invocation_parameters = metadata.get("invocation_parameters", {})
        self.description = metadata.get("description", "")
        self.template_format = metadata.get("template_format", "MUSTACHE")

    def __repr__(self) -> str:
        return f"ArizePhoenixPromptTemplate(id='{self.template_id}', model='{self.model}')"


class ArizePhoenixTemplateManager:
    """
    Manager for loading and rendering prompt templates from Arize Phoenix.

    Supports:
    - Fetching prompt versions from Arize Phoenix API
    - Workspace-based access control through Arize Phoenix permissions
    - Mustache/Handlebars-style templating (using Jinja2)
    - Model configuration and invocation parameters
    - Multi-message chat templates
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        prompt_id: str | None = None,
    ):
        self.api_key = api_key
        self.api_base = api_base
        self.prompt_id = prompt_id
        self.prompts: dict[str, ArizePhoenixPromptTemplate] = {}
        self.arize_client = ArizePhoenixClient(api_key=self.api_key, api_base=self.api_base)

        # Templates fetched from Arize Phoenix come from external workspace
        # users; in a plain `Environment()` a malicious template could reach
        # `__class__.__init__.__globals__` and execute arbitrary code on the
        # proxy host. The sandbox blocks that attribute traversal while
        # leaving normal `{{ var }}` substitution intact. Matches the
        # dotprompt manager's hardening.
        from jinja2 import DictLoader, select_autoescape
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        self.jinja_env = ImmutableSandboxedEnvironment(
            loader=DictLoader({}),
            autoescape=select_autoescape(["html", "xml"]),
            # Use Mustache/Handlebars-style delimiters
            variable_start_string="{{",
            variable_end_string="}}",
            block_start_string="{%",
            block_end_string="%}",
            comment_start_string="{#",
            comment_end_string="#}",
        )

        # Load prompt from Arize Phoenix if prompt_id is provided
        if self.prompt_id:
            self.load_prompt_from_arize(self.prompt_id)

    def load_prompt_from_arize(self, prompt_version_id: str) -> None:
        """Load a specific prompt version from Arize Phoenix."""
        try:
            # Fetch the prompt version from Arize Phoenix
            prompt_data: Final = self.arize_client.get_prompt_version(prompt_version_id)

            if prompt_data:
                template: Final = self._parse_prompt_data(prompt_data, prompt_version_id)
                self.prompts[prompt_version_id] = template
            else:
                raise ValueError(f"Prompt version '{prompt_version_id}' not found")
        except Exception as e:
            raise Exception(f"Failed to load prompt version '{prompt_version_id}' from Arize Phoenix: {e}")

    _load_prompt_from_arize = load_prompt_from_arize

    def _parse_prompt_data(self, data: Mapping[str, object], prompt_version_id: str) -> ArizePhoenixPromptTemplate:
        """Parse Arize Phoenix prompt data and extract messages and metadata."""
        messages: Final = require_get(data.get("template", {})).get("messages", [])

        # Extract invocation parameters
        invocation_params: Final = data.get("invocation_parameters", {})
        provider_params: Final = require_get(_provider_params_of(invocation_params))

        # Build metadata dictionary
        metadata: Final[ArizePhoenixPromptMetadata] = {
            "model_name": data.get("model_name"),
            "model_provider": data.get("model_provider"),
            "description": data.get("description", ""),
            "template_type": data.get("template_type"),
            "template_format": data.get("template_format", "MUSTACHE"),
            "invocation_parameters": invocation_params,
            "temperature": provider_params.get("temperature"),
            "max_tokens": provider_params.get("max_tokens"),
        }

        return ArizePhoenixPromptTemplate(
            template_id=prompt_version_id,
            messages=messages,
            metadata=metadata,
        )

    def render_template(
        self, template_id: str, variables: Mapping[str, object] | None = None
    ) -> list[AllMessageValues]:
        """Render a template with the given variables and return formatted messages."""
        if template_id not in self.prompts:
            raise ValueError(f"Template '{template_id}' not found")

        template: Final = self.prompts[template_id]
        rendered_messages: Final[list[AllMessageValues]] = []

        for message in map(require_get, iter_items(template.messages)):
            role = message.get("role", "user")
            content_parts = message.get("content", [])

            # Render each content part
            rendered_content_parts = []
            for part in map(require_get, iter_items(content_parts)):
                if part.get("type") == "text":
                    text = part.get("text", "")
                    # Render the text with Jinja2 (Mustache-style)
                    jinja_template = self.jinja_env.from_string(
                        text  # pyright: ignore[reportArgumentType]  # from_string raises its own TypeError
                    )
                    rendered_text = jinja_template.render(**(variables or {}))
                    rendered_content_parts.append(rendered_text)
                else:
                    # Handle other content types if needed
                    rendered_content_parts.append(part)

            # Combine rendered content
            final_content = " ".join(rendered_content_parts)

            rendered_messages.append(
                cast("AllMessageValues", {"role": role, "content": final_content})  # cast-ok: Phoenix roles are OpenAI
            )

        return rendered_messages

    def get_template(self, template_id: str) -> ArizePhoenixPromptTemplate | None:
        """Get a template by ID."""
        return self.prompts.get(template_id)

    def list_templates(self) -> list[str]:
        """List all available template IDs."""
        return list(self.prompts.keys())


class ArizePhoenixPromptManager(CustomPromptManagement):
    """
    Arize Phoenix prompt manager that integrates with LiteLLM's prompt management system.

    This class enables using prompt versions from Arize Phoenix with the
    litellm completion() function by implementing the PromptManagementBase interface.

    Usage:
        # Configure Arize Phoenix access
        arize_config = {
            "workspace": "your-workspace",
            "access_token": "your-token",
        }

        # Use with completion
        response = litellm.completion(
            model="arize/gpt-4o",
            prompt_id="UHJvbXB0VmVyc2lvbjox",
            prompt_variables={"question": "What is AI?"},
            arize_config=arize_config,
            messages=[{"role": "user", "content": "This will be combined with the prompt"}]
        )
    """

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        prompt_id: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.api_key = api_key
        self.api_base = api_base
        self.prompt_id = prompt_id
        self._prompt_manager: ArizePhoenixTemplateManager | None = None

    @property
    def integration_name(self) -> str:
        """Integration name used in model names like 'arize/gpt-4o'."""
        return "arize"

    @property
    def prompt_manager(self) -> ArizePhoenixTemplateManager:
        """Get or create the prompt manager instance."""
        if self._prompt_manager is None:
            self._prompt_manager = ArizePhoenixTemplateManager(
                api_key=self.api_key,
                api_base=self.api_base,
                prompt_id=self.prompt_id,
            )
        return self._prompt_manager

    def get_prompt_template(
        self,
        prompt_id: str,
        prompt_variables: Mapping[str, object] | None = None,
    ) -> tuple[list[AllMessageValues], dict[str, object]]:
        """
        Get a prompt template and render it with variables.

        Args:
            prompt_id: The ID of the prompt version
            prompt_variables: Variables to substitute in the template

        Returns:
            Tuple of (rendered_messages, metadata)
        """
        template: Final = self.prompt_manager.get_template(prompt_id)
        if not template:
            raise ValueError(f"Prompt template '{prompt_id}' not found")

        # Render the template
        rendered_messages: Final = self.prompt_manager.render_template(prompt_id, prompt_variables or {})

        # Extract metadata
        metadata: Final[dict[str, object]] = {
            "model": template.model,
            "temperature": template.temperature,
            "max_tokens": template.max_tokens,
        }

        # Add additional invocation parameters
        invocation_params: Final = template.invocation_parameters
        provider_name: Final = next(
            (name for name in ("openai", "anthropic") if json_contains(invocation_params, name)), None
        )
        provider_params: Final = (
            ()
            if provider_name is None
            else require_attributes(subscript(invocation_params, provider_name), _SupportsItems, "items").items()
        )

        # Add any additional parameters
        for key, value in provider_params:
            if key not in metadata:
                metadata[key] = value

        return rendered_messages, metadata

    def pre_call_hook(
        self,
        user_id: str | None,
        messages: list[AllMessageValues],
        function_call: dict[str, object] | str | None = None,
        litellm_params: dict[str, object] | None = None,
        prompt_id: str | None = None,
        prompt_variables: dict[str, object] | None = None,
        **kwargs: object,
    ) -> tuple[list[AllMessageValues], dict[str, object] | None]:
        """
        Pre-call hook that processes the prompt template before making the LLM call.
        """
        if not prompt_id:
            return messages, litellm_params

        try:
            # Get the rendered messages and metadata
            rendered_messages, prompt_metadata = self.get_prompt_template(prompt_id, prompt_variables)

            # Merge rendered messages with existing messages
            if rendered_messages:
                # Prepend rendered messages to existing messages
                final_messages = rendered_messages + messages
            else:
                final_messages = messages

            # Update litellm_params with prompt metadata
            if litellm_params is None:
                litellm_params = {}

            # Apply model and parameters from prompt metadata
            if prompt_metadata.get("model") and not self.ignore_prompt_manager_model:
                litellm_params["model"] = prompt_metadata["model"]

            if not self.ignore_prompt_manager_optional_params:
                for param in [
                    "temperature",
                    "max_tokens",
                    "top_p",
                    "frequency_penalty",
                    "presence_penalty",
                ]:
                    if prompt_metadata.get(param) is not None:
                        litellm_params[param] = prompt_metadata[param]

            return final_messages, litellm_params

        except Exception as e:
            # Log error but don't fail the call
            from litellm._logging import verbose_proxy_logger

            verbose_proxy_logger.error("Error in Arize Phoenix prompt pre_call_hook: %s", e)
            return messages, litellm_params

    def get_available_prompts(self) -> list[str]:
        """Get list of available prompt IDs."""
        return self.prompt_manager.list_templates()

    def reload_prompts(self) -> None:
        """Reload prompts from Arize Phoenix."""
        if self.prompt_id:
            self._prompt_manager = None  # Reset to force reload
            _ = self.prompt_manager  # access triggers lazy reload

    def should_run_prompt_management(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> bool:
        """
        Determine if prompt management should run based on the prompt_id.

        Arize Phoenix needs a prompt_id to compile, so it declines requests without one;
        prompt loading itself happens in the _compile_prompt_helper method.
        """
        return prompt_id is not None

    def _compile_prompt_helper(
        self,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
    ) -> PromptManagementClient:
        """
        Compile an Arize Phoenix prompt template into a PromptManagementClient structure.

        This method:
        1. Loads the prompt version from Arize Phoenix
        2. Renders it with the provided variables
        3. Returns formatted chat messages
        4. Extracts model and optional parameters from metadata
        """
        if prompt_id is None:
            raise ValueError("prompt_id is required for Arize Phoenix prompt manager")
        try:
            # Load the prompt from Arize Phoenix if not already loaded
            if prompt_id not in self.prompt_manager.prompts:
                self.prompt_manager.load_prompt_from_arize(prompt_id)

            # Get the rendered messages and metadata
            rendered_messages, prompt_metadata = self.get_prompt_template(prompt_id, prompt_variables)

            # Extract model from metadata (if specified)
            raw_template_model: Final = prompt_metadata.get("model")
            template_model: Final = raw_template_model if isinstance(raw_template_model, str) else None

            # Extract optional parameters from metadata
            optional_params: Final[dict[str, object]] = {}
            for param in [
                "temperature",
                "max_tokens",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
            ]:
                if prompt_metadata.get(param) is not None:
                    optional_params[param] = prompt_metadata[param]

            return PromptManagementClient(
                prompt_id=prompt_id,
                prompt_template=rendered_messages,
                prompt_template_model=template_model,
                prompt_template_optional_params=optional_params,
                completed_messages=None,
            )

        except Exception as e:
            raise ValueError(f"Error compiling prompt '{prompt_id}': {e}")

    async def async_compile_prompt_helper(
        self,
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
    ) -> PromptManagementClient:
        """
        Async version of compile prompt helper. Since Arize Phoenix operations are synchronous,
        this simply delegates to the sync version.
        """
        if prompt_id is None:
            raise ValueError("prompt_id is required for Arize Phoenix prompt manager")
        return self._compile_prompt_helper(
            prompt_id=prompt_id,
            prompt_spec=prompt_spec,
            prompt_variables=prompt_variables,
            dynamic_callback_params=dynamic_callback_params,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
        )

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_id: str | None,
        prompt_variables: dict[str, object] | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
        prompt_spec: PromptSpec | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        ignore_prompt_manager_model: bool | None = False,
        ignore_prompt_manager_optional_params: bool | None = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        """
        Get chat completion prompt from Arize Phoenix and return processed model, messages, and parameters.
        """
        return PromptManagementBase.get_chat_completion_prompt(
            self,
            model,
            messages,
            non_default_params,
            prompt_id,
            prompt_variables,
            dynamic_callback_params,
            prompt_spec=prompt_spec,
            prompt_label=prompt_label,
            prompt_version=prompt_version,
            ignore_prompt_manager_model=ignore_prompt_manager_model,
            ignore_prompt_manager_optional_params=ignore_prompt_manager_optional_params,
        )
