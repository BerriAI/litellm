from typing import Final, cast
from urllib.parse import urlparse

from pydantic import ValidationError

import litellm
from litellm.constants import (
    NADIR_DEFAULT_API_BASE,
    PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO,
    REPLICATE_MODEL_NAME_WITH_ID_LENGTH,
    TOGETHER_AI_API_KEY_ENV_VARS,
    ZOOM_AI_DEFAULT_API_BASE,
)
from litellm.litellm_core_utils.fallback_generalizations import (
    match_routing_generalization,
)
from litellm.litellm_core_utils.model_latest_aliases import resolve_model_latest_alias
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.llms.opencode.common_utils import is_opencode_api_base
from litellm.secret_managers.main import get_secret, get_secret_str

from ..types.router import GenericLiteLLMParams, LiteLLM_Params


def _get_together_ai_api_key() -> str | None:
    return next(filter(None, (get_secret_str(name) for name in TOGETHER_AI_API_KEY_ENV_VARS)), None)


def invalid_provider_routing_hints_message(error: ValidationError) -> str:
    return "; ".join(
        f"Invalid {'.'.join(str(part) for part in detail['loc'])}: {detail['msg']}" for detail in error.errors()
    )


def _endpoint_matches_api_base(endpoint: str, api_base: str) -> bool:
    """
    Match a registered openai-compatible endpoint against a caller-supplied
    ``api_base`` using parsed-URL semantics, not unanchored substring search.

    Both inputs may be a bare hostname (``api.perplexity.ai``), host+path
    (``api.deepinfra.com/v1/openai``), or a full URL
    (``https://api.cerebras.ai/v1``). Hostnames must match exactly
    (case-insensitive); if the registered endpoint has a non-trivial path,
    the api_base path must start with it on a segment boundary.

    The naive ``endpoint in api_base`` shape lets a caller pass
    ``https://attacker.com/api.groq.com/openai/v1`` to coerce the proxy
    into reading the server's GROQ_API_KEY from the environment and
    forwarding it to the attacker's host as a Bearer credential.
    """

    def _parse(value: str):
        # Ensure urlparse sees a scheme so it populates hostname / path.
        normalized: Final = value if "://" in value else f"https://{value}"
        return urlparse(normalized)

    parsed_endpoint: Final = _parse(endpoint)
    parsed_url: Final = _parse(api_base)

    endpoint_host: Final = (parsed_endpoint.hostname or "").lower()
    url_host: Final = (parsed_url.hostname or "").lower()
    if not endpoint_host or endpoint_host != url_host:
        return False

    endpoint_path: Final = parsed_endpoint.path.rstrip("/")
    if not endpoint_path:
        return True
    url_path: Final = parsed_url.path.rstrip("/")
    return url_path == endpoint_path or url_path.startswith(endpoint_path + "/")


def _is_default_https_origin(api_base: str) -> bool:
    """True when ``api_base`` is HTTPS on the default port, the only origin a provider is inferred for."""
    parsed: Final = urlparse(api_base if "://" in api_base else f"https://{api_base}")
    try:
        port: Final = parsed.port
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and port in (None, 443)


def is_openai_compatible_endpoint(api_base: str) -> bool:
    return any(_endpoint_matches_api_base(endpoint, api_base) for endpoint in litellm.openai_compatible_endpoints)


def is_non_openai_azure_model(model: str) -> bool:
    try:
        model_name: Final = model.split("/", 1)[1]
        if model_name in litellm.cohere_chat_models or f"mistral/{model_name}" in litellm.mistral_chat_models:
            return True
    except Exception:
        return False
    return False


_is_non_openai_azure_model = is_non_openai_azure_model


def handle_cohere_chat_model_custom_llm_provider(
    model: str, custom_llm_provider: str | None = None
) -> tuple[str, str | None]:
    """
    if user sets model = "cohere/command-r" -> use custom_llm_provider = "cohere_chat"

    Args:
        model:
        custom_llm_provider:

    Returns:
        model, custom_llm_provider
    """

    if custom_llm_provider:
        if custom_llm_provider == "cohere" and model in litellm.cohere_chat_models:
            return model, "cohere_chat"

    if model and "/" in model:
        _custom_llm_provider, _model = model.split("/", 1)
        if _custom_llm_provider and _custom_llm_provider == "cohere" and _model in litellm.cohere_chat_models:
            return _model, "cohere_chat"

    return model, custom_llm_provider


def handle_anthropic_text_model_custom_llm_provider(
    model: str, custom_llm_provider: str | None = None
) -> tuple[str, str | None]:
    """
    if user sets model = "anthropic/claude-2" -> use custom_llm_provider = "anthropic_text"

    Args:
        model:
        custom_llm_provider:

    Returns:
        model, custom_llm_provider
    """

    if custom_llm_provider:
        if custom_llm_provider == "anthropic" and litellm.AnthropicTextConfig.is_anthropic_text_model(model):
            return model, "anthropic_text"

    if model and "/" in model:
        _custom_llm_provider, _model = model.split("/", 1)
        if (
            _custom_llm_provider
            and _custom_llm_provider == "anthropic"
            and litellm.AnthropicTextConfig.is_anthropic_text_model(_model)
        ):
            return _model, "anthropic_text"

    return model, custom_llm_provider


def declared_provider(model: str | None, custom_llm_provider: str | None = None) -> str | None:
    return custom_llm_provider or (model.split("/", 1)[0] if model and "/" in model else None)


def declared_authenticating_provider(model: str | None, custom_llm_provider: str | None = None) -> str | None:
    """The authenticating provider this pair already names, or None.

    get_llm_provider runs the OAuth device flow for github_copilot and chatgpt, because their
    provider info includes the key it unlocks. For a metadata question that flow is pure hazard,
    and for a declared pair the resolver's answer is the declaration itself, so metadata callers
    adopt the declaration instead of resolving.
    """
    declared: Final = declared_provider(model, custom_llm_provider)
    return declared if declared in PROVIDERS_THAT_AUTHENTICATE_ON_PROVIDER_INFO else None


def resolve_model_and_provider_for_metadata(
    model: str, custom_llm_provider: str | None = None, api_base: str | None = None
) -> tuple[str, str]:
    declared: Final = declared_authenticating_provider(model, custom_llm_provider)
    if declared is not None:
        return model.removeprefix(f"{declared}/"), declared
    resolved_model, resolved_provider, _, _ = get_llm_provider(
        model=model, custom_llm_provider=custom_llm_provider, api_base=api_base
    )
    return resolved_model, resolved_provider


def declared_login_provider(
    model: str | None, custom_llm_provider: str | None = None, use_litellm_proxy: bool = False
) -> str | None:
    """The provider whose login get_llm_provider would run to resolve this pair, or None.

    A call routed to the LiteLLM proxy, by default or by its own `use_litellm_proxy`, runs no provider login,
    so it names no provider here.
    """
    declared: Final = declared_authenticating_provider(model, custom_llm_provider)
    if declared is None or use_litellm_proxy or litellm.LiteLLMProxyChatConfig.should_use_litellm_proxy_by_default():
        return None
    return declared


def resolve_model_and_provider_without_login(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    use_litellm_proxy: bool = False,
) -> tuple[str, str]:
    """Resolve the pair as get_llm_provider does, without running a provider login.

    A call's own `use_litellm_proxy` changes the answer only for a provider whose lookup would run its login,
    so every other provider resolves exactly as get_llm_provider resolves it.
    """
    declared: Final = declared_login_provider(model, custom_llm_provider, use_litellm_proxy)
    if declared is not None:
        return model.removeprefix(f"{declared}/"), declared
    login_sent_to_the_proxy: Final = (
        use_litellm_proxy and declared_authenticating_provider(model, custom_llm_provider) is not None
    )
    resolved_model, resolved_provider, _, _ = get_llm_provider(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=api_base,
        litellm_params=GenericLiteLLMParams(use_litellm_proxy=True) if login_sent_to_the_proxy else None,
    )
    return resolved_model, resolved_provider


def inferred_provider(model: str | None) -> str | None:
    if not model:
        return None
    declared: Final = declared_authenticating_provider(model)
    if declared is not None:
        return declared
    try:
        return get_llm_provider(model=model)[1]
    except Exception:  # noqa: BLE001  # get_llm_provider raises for an unknown name, which then has no provider
        return None


def get_llm_provider(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    litellm_params: GenericLiteLLMParams | None = None,
    *,
    azure_chat_has_explicit_entra: bool = False,
) -> tuple[str, str, str | None, str | None]:
    resolved_model, provider, dynamic_api_key, resolved_api_base = _get_llm_provider(
        model,
        custom_llm_provider,
        api_base,
        api_key,
        litellm_params,
        azure_chat_has_explicit_entra=azure_chat_has_explicit_entra,
    )
    return resolve_model_latest_alias(resolved_model, provider), provider, dynamic_api_key, resolved_api_base


def _get_llm_provider(
    model: str,
    custom_llm_provider: str | None = None,
    api_base: str | None = None,
    api_key: str | None = None,
    litellm_params: GenericLiteLLMParams | None = None,
    *,
    azure_chat_has_explicit_entra: bool = False,
) -> tuple[str, str, str | None, str | None]:
    """
    Returns the provider for a given model name - e.g. 'azure/chatgpt-v-2' -> 'azure'

    For router -> Can also give the whole litellm param dict -> this function will extract the relevant details

    Raises Error - if unable to map model to a provider

    Return model, custom_llm_provider, dynamic_api_key, api_base
    """
    try:
        # Early validation - model is required
        if model is None:
            raise ValueError("model parameter is required but was None. Please provide a valid model name.")

        if litellm.LiteLLMProxyChatConfig.should_use_litellm_proxy_by_default(
            litellm_params=cast(LiteLLM_Params | None, litellm_params)
        ):
            return litellm.LiteLLMProxyChatConfig.litellm_proxy_get_custom_llm_provider_info(
                model=model, api_base=api_base, api_key=api_key
            )

        ## IF LITELLM PARAMS GIVEN ##
        if litellm_params:
            if custom_llm_provider is None and api_base is None and api_key is None:
                custom_llm_provider = litellm_params.custom_llm_provider
                api_base = litellm_params.api_base
                api_key = litellm_params.api_key

        dynamic_api_key = None
        # check if llm provider provided
        # AZURE AI-Studio Logic - Azure AI Studio supports AZURE/Cohere
        # If User passes azure/command-r-plus -> we should send it to cohere_chat/command-r-plus
        if model.split("/", 1)[0] == "azure":
            if is_non_openai_azure_model(model):
                custom_llm_provider = "openai"
                return model, custom_llm_provider, dynamic_api_key, api_base

        ### Handle cases when custom_llm_provider is set to cohere/command-r-plus but it should use cohere_chat route
        model, custom_llm_provider = handle_cohere_chat_model_custom_llm_provider(model, custom_llm_provider)

        model, custom_llm_provider = handle_anthropic_text_model_custom_llm_provider(model, custom_llm_provider)

        if custom_llm_provider and (
            model.split("/")[0] != custom_llm_provider
        ):  # handle scenario where model="azure/*" and custom_llm_provider="azure"
            model = custom_llm_provider + "/" + model

        # OpenRouter: when the router/proxy already set custom_llm_provider,
        # the model may still carry LiteLLM's "openrouter/" routing prefix.
        # Native IDs like "openrouter/auto" must stay intact for the API; IDs
        # like "openrouter/anthropic/claude-3.5-sonnet" must become
        # "anthropic/claude-3.5-sonnet" (OpenRouter expects provider/model).
        if custom_llm_provider == "openrouter" and model.startswith("openrouter/"):
            remainder: Final = model[len("openrouter/") :]
            if "/" in remainder:
                return remainder, custom_llm_provider, dynamic_api_key, api_base
            return model, custom_llm_provider, dynamic_api_key, api_base

        # Check JSON-configured providers FIRST (before enum-based provider_list)
        provider_prefix: Final = model.split("/", 1)[0]
        if len(model.split("/")) > 1 and JSONProviderRegistry.exists(provider_prefix):
            return _get_openai_compatible_provider_info(
                model=model,
                api_base=api_base,
                api_key=api_key,
                dynamic_api_key=dynamic_api_key,
                litellm_params=litellm_params,
                azure_chat_has_explicit_entra=azure_chat_has_explicit_entra,
            )

        # check if llm provider part of model name

        if (
            model.split("/", 1)[0] in litellm.provider_list
            and model.split("/", 1)[0] not in litellm.model_list_set
            and len(model.split("/"))
            > 1  # handle edge case where user passes in `litellm --model mistral` https://github.com/BerriAI/litellm/issues/1351
        ):
            return _get_openai_compatible_provider_info(
                model=model,
                api_base=api_base,
                api_key=api_key,
                dynamic_api_key=dynamic_api_key,
                litellm_params=litellm_params,
                azure_chat_has_explicit_entra=azure_chat_has_explicit_entra,
            )
        elif model.split("/", 1)[0] in litellm.provider_list:
            custom_llm_provider = model.split("/", 1)[0]
            model = model.split("/", 1)[1]
            if api_base is not None and not isinstance(api_base, str):
                raise Exception(f"api base needs to be a string. api_base={api_base}")
            if dynamic_api_key is not None and not isinstance(dynamic_api_key, str):
                raise Exception(f"dynamic_api_key needs to be a string. Got type={type(dynamic_api_key).__name__}")
            return model, custom_llm_provider, dynamic_api_key, api_base
        if "/" in model and is_registered_custom_provider(provider_prefix):
            return model.split("/", 1)[1], provider_prefix, dynamic_api_key, api_base
        # check if api base is a known openai compatible endpoint
        if api_base:
            for endpoint in litellm.openai_compatible_endpoints:
                if _endpoint_matches_api_base(endpoint, api_base):
                    if endpoint == "api.perplexity.ai":
                        custom_llm_provider = "perplexity"
                        dynamic_api_key = get_secret_str("PERPLEXITYAI_API_KEY")
                    elif endpoint == "api.endpoints.anyscale.com/v1":
                        custom_llm_provider = "anyscale"
                        dynamic_api_key = get_secret_str("ANYSCALE_API_KEY")
                    elif endpoint == "api.deepinfra.com/v1/openai":
                        custom_llm_provider = "deepinfra"
                        dynamic_api_key = get_secret_str("DEEPINFRA_API_KEY")
                    elif endpoint == "api.clfaigateway.dev/v1":
                        custom_llm_provider = "clf_ai_gateway"  # rebind-ok: endpoint inference, like every branch
                        clf_env_key = get_secret_str("CLF_AI_GATEWAY_API_KEY")
                        dynamic_api_key = api_key or clf_env_key
                    elif endpoint == "api.mistral.ai/v1":
                        custom_llm_provider = "mistral"
                        dynamic_api_key = get_secret_str("MISTRAL_API_KEY")
                    elif endpoint == "api.groq.com/openai/v1":
                        custom_llm_provider = "groq"
                        dynamic_api_key = get_secret_str("GROQ_API_KEY")
                    elif endpoint == "https://integrate.api.nvidia.com/v1":
                        custom_llm_provider = "nvidia_nim"
                        dynamic_api_key = get_secret_str("NVIDIA_NIM_API_KEY")
                    elif endpoint == "https://api.cerebras.ai/v1":
                        custom_llm_provider = "cerebras"
                        dynamic_api_key = get_secret_str("CEREBRAS_API_KEY")
                    elif endpoint == NADIR_DEFAULT_API_BASE:
                        custom_llm_provider = "nadir"  # rebind-ok: mirrors sibling endpoint branches
                        dynamic_api_key = (
                            get_secret_str("NADIR_API_KEY") if api_base.lower().startswith("https://") else None
                        )
                    elif endpoint == "https://inference.baseten.co/v1":
                        custom_llm_provider = "baseten"
                        dynamic_api_key = get_secret_str("BASETEN_API_KEY")
                    elif endpoint == "https://api.sambanova.ai/v1":
                        custom_llm_provider = "sambanova"
                        dynamic_api_key = get_secret_str("SAMBANOVA_API_KEY")
                    elif endpoint == "https://api.ai21.com/studio/v1":
                        custom_llm_provider = "ai21_chat"
                        dynamic_api_key = get_secret_str("AI21_API_KEY")
                    elif endpoint == "codestral.mistral.ai/v1/chat/completions":
                        custom_llm_provider = "codestral"
                        dynamic_api_key = get_secret_str("CODESTRAL_API_KEY")
                    elif endpoint == "codestral.mistral.ai/v1/fim/completions":
                        custom_llm_provider = "text-completion-codestral"
                        dynamic_api_key = get_secret_str("CODESTRAL_API_KEY")
                    elif endpoint == "app.empower.dev/api/v1":
                        custom_llm_provider = "empower"
                        dynamic_api_key = get_secret_str("EMPOWER_API_KEY")
                    elif endpoint == "api.deepseek.com/v1":
                        custom_llm_provider = "deepseek"
                        dynamic_api_key = get_secret_str("DEEPSEEK_API_KEY")
                    elif endpoint == "api.together.ai/v1" or endpoint == "api.together.xyz/v1":
                        custom_llm_provider = "together_ai"
                        dynamic_api_key = api_key or _get_together_ai_api_key()
                    elif endpoint == "ollama.com":
                        custom_llm_provider = "ollama"
                        dynamic_api_key = get_secret_str("OLLAMA_API_KEY")
                    elif endpoint == "https://api.friendli.ai/serverless/v1":
                        custom_llm_provider = "friendliai"
                        dynamic_api_key = get_secret_str("FRIENDLIAI_API_KEY") or get_secret("FRIENDLI_TOKEN")
                    elif endpoint == "api.galadriel.com/v1":
                        custom_llm_provider = "galadriel"
                        dynamic_api_key = get_secret_str("GALADRIEL_API_KEY")
                    elif endpoint == "https://api.llama.com/compat/v1":
                        custom_llm_provider = "meta_llama"
                        dynamic_api_key = api_key or get_secret_str("LLAMA_API_KEY")
                    elif endpoint == "https://api.featherless.ai/v1":
                        custom_llm_provider = "featherless_ai"
                        dynamic_api_key = get_secret_str("FEATHERLESS_AI_API_KEY")
                    elif endpoint in (
                        "api.tokenfactory.nebius.com/v1",
                        "api.studio.nebius.ai/v1",
                    ) and _is_default_https_origin(api_base):
                        custom_llm_provider = "nebius"  # rebind-ok: endpoint inference, like every branch
                        dynamic_api_key = litellm.NebiusConfig.get_api_key(api_key)
                    elif endpoint == litellm.NscaleConfig.API_BASE_URL:
                        custom_llm_provider = "nscale"
                        dynamic_api_key = litellm.NscaleConfig.get_api_key()
                    elif endpoint == "dashscope-intl.aliyuncs.com/compatible-mode/v1":
                        custom_llm_provider = "dashscope"
                        dynamic_api_key = get_secret_str("DASHSCOPE_API_KEY")
                    elif endpoint == "https://api-inference.modelscope.cn/v1":
                        custom_llm_provider = "modelscope"
                        dynamic_api_key = get_secret_str("MODELSCOPE_API_KEY")
                    elif endpoint == "api.moonshot.ai/v1":
                        custom_llm_provider = "moonshot"
                        dynamic_api_key = get_secret_str("MOONSHOT_API_KEY")
                    elif (
                        endpoint == "api.minimax.io/anthropic"
                        or endpoint == "api.minimaxi.com/anthropic"
                        or endpoint == "api.minimax.io/v1"
                        or endpoint == "api.minimaxi.com/v1"
                    ):
                        custom_llm_provider = "minimax"
                        dynamic_api_key = get_secret_str("MINIMAX_API_KEY")
                    elif endpoint == "platform.publicai.co/v1":
                        custom_llm_provider = "publicai"
                        dynamic_api_key = get_secret_str("PUBLICAI_API_KEY")
                    elif endpoint == "https://api.synthetic.new/openai/v1":
                        custom_llm_provider = "synthetic"
                        dynamic_api_key = get_secret_str("SYNTHETIC_API_KEY")
                    elif endpoint == "https://api.stima.tech/v1":
                        custom_llm_provider = "apertis"
                        dynamic_api_key = get_secret_str("STIMA_API_KEY")
                    elif endpoint == "https://nano-gpt.com/api/v1":
                        custom_llm_provider = "nano-gpt"
                        dynamic_api_key = get_secret_str("NANOGPT_API_KEY")
                    elif endpoint == "https://api.poe.com/v1":
                        custom_llm_provider = "poe"
                        dynamic_api_key = get_secret_str("POE_API_KEY")
                    elif endpoint == "https://llm.chutes.ai/v1/":
                        custom_llm_provider = "chutes"
                        dynamic_api_key = get_secret_str("CHUTES_API_KEY")
                    elif endpoint == "https://api.v0.dev/v1":
                        custom_llm_provider = "v0"
                        dynamic_api_key = get_secret_str("V0_API_KEY")
                    elif endpoint == "https://api.lambda.ai/v1":
                        custom_llm_provider = "lambda_ai"
                        dynamic_api_key = get_secret_str("LAMBDA_API_KEY")
                    elif endpoint == "https://api.inceptionlabs.ai/v1":
                        custom_llm_provider = "inception"
                        dynamic_api_key = get_secret_str("INCEPTION_API_KEY")
                    elif endpoint in (
                        "https://api.hyperbolic.ai/inference/v1",
                        "https://api.hyperbolic.xyz/v1",
                    ) and _is_default_https_origin(api_base):
                        custom_llm_provider = "hyperbolic"
                        dynamic_api_key = api_key or get_secret_str("HYPERBOLIC_API_KEY")
                    elif endpoint == "https://ai-gateway.vercel.sh/v1":
                        custom_llm_provider = "vercel_ai_gateway"
                        dynamic_api_key = get_secret_str("VERCEL_AI_GATEWAY_API_KEY")
                    elif endpoint == "https://api.edenai.run/v3":
                        custom_llm_provider = "edenai"  # rebind-ok: api_base detection resolves the provider in place
                        dynamic_api_key = get_secret_str("EDENAI_API_KEY")
                    elif endpoint == "https://api.inference.wandb.ai/v1":
                        custom_llm_provider = "wandb"
                        dynamic_api_key = get_secret_str("WANDB_API_KEY")
                    elif endpoint == "https://pinstripes.io/v1":
                        custom_llm_provider = "pinstripes"
                        dynamic_api_key = get_secret_str("PINSTRIPES_API_KEY")
                    elif endpoint == "https://api.meta.ai/v1":
                        custom_llm_provider = "meta"
                        dynamic_api_key = get_secret_str("META_API_KEY")
                    elif endpoint == "https://gigachat.devices.sberbank.ru/api/v1":
                        custom_llm_provider = "gigachat"
                        dynamic_api_key = get_secret_str("GIGACHAT_API_KEY")
                    elif (json_provider := JSONProviderRegistry.get_by_base_url(endpoint)) is not None:
                        custom_llm_provider = json_provider.slug
                        dynamic_api_key = api_key if api_key is not None else json_provider.api_key_from(get_secret_str)

                    if api_base is not None and not isinstance(api_base, str):
                        raise Exception(f"api base needs to be a string. api_base={api_base}")
                    if dynamic_api_key is not None and not isinstance(dynamic_api_key, str):
                        raise Exception(f"dynamic_api_key needs to be a string. dynamic_api_key={dynamic_api_key}")
                    return model, custom_llm_provider, dynamic_api_key, api_base

        # check if model in known model provider list  -> for huggingface models, raise exception as they don't have a fixed provider (can be togetherai, anyscale, baseten, runpod, et.)
        ## openai - chatcompletion + text completion
        if (
            model in litellm.open_ai_chat_completion_models
            or "ft:gpt-3.5-turbo" in model
            or "ft:gpt-4" in model  # catches ft:gpt-4-0613, ft:gpt-4o
            or model.startswith("gpt-image")
            or model in litellm.openai_video_generation_models
        ):
            custom_llm_provider = "openai"
        elif model in litellm.open_ai_text_completion_models:
            custom_llm_provider = "text-completion-openai"
        ## anthropic
        elif model in litellm.anthropic_models:
            if litellm.AnthropicTextConfig.is_anthropic_text_model(model):
                custom_llm_provider = "anthropic_text"
            else:
                custom_llm_provider = "anthropic"
        ## cohere
        elif model in litellm.cohere_models or model in litellm.cohere_embedding_models:
            custom_llm_provider = "cohere"
        ## cohere chat models
        elif model in litellm.cohere_chat_models:
            custom_llm_provider = "cohere_chat"
        ## replicate
        elif model in litellm.replicate_models or (":" in model and len(model) > REPLICATE_MODEL_NAME_WITH_ID_LENGTH):
            model_parts: Final = model.split(":")
            if (
                len(model_parts) > 1 and len(model_parts[1]) == REPLICATE_MODEL_NAME_WITH_ID_LENGTH
            ):  ## checks if model name has a 64 digit code - e.g. "meta/llama-2-70b-chat:02e509c789964a7ea8736978a43525956ef40397be9033abf9fd2badfe68c9e3"
                custom_llm_provider = "replicate"
            elif model in litellm.replicate_models:
                custom_llm_provider = "replicate"
        ## openrouter
        elif model in litellm.openrouter_models:
            custom_llm_provider = "openrouter"
        ## maritalk
        elif model in litellm.maritalk_models:
            custom_llm_provider = "maritalk"
        ## vertex - text + chat + language (gemini) models
        elif (
            model in litellm.vertex_chat_models
            or model in litellm.vertex_code_chat_models
            or model in litellm.vertex_text_models
            or model in litellm.vertex_code_text_models
            or model in litellm.vertex_language_models
            or model in litellm.vertex_embedding_models
            or model in litellm.vertex_vision_models
            or model in litellm.vertex_ai_image_models
            or model in litellm.vertex_ai_video_models
        ):
            custom_llm_provider = "vertex_ai"
        ## ai21
        elif model in litellm.ai21_chat_models or model in litellm.ai21_models:
            custom_llm_provider = "ai21_chat"
            api_base = api_base or get_secret("AI21_API_BASE") or "https://api.ai21.com/studio/v1"
            dynamic_api_key = api_key or get_secret("AI21_API_KEY")
        ## aleph_alpha
        elif model in litellm.aleph_alpha_models:
            custom_llm_provider = "aleph_alpha"
        ## baseten
        elif model in litellm.baseten_models:
            custom_llm_provider = "baseten"
        ## nlp_cloud
        elif model in litellm.nlp_cloud_models:
            custom_llm_provider = "nlp_cloud"
        ## petals
        elif model in litellm.petals_models:
            custom_llm_provider = "petals"
        ## bedrock
        elif (
            model in litellm.bedrock_models
            or model in litellm.bedrock_embedding_models
            or model in litellm.bedrock_converse_models
        ):
            custom_llm_provider = "bedrock"
        elif model in litellm.watsonx_models:
            custom_llm_provider = "watsonx"
        # openai embeddings
        elif model in litellm.open_ai_embedding_models:
            custom_llm_provider = "openai"
        elif model in litellm.empower_models:
            custom_llm_provider = "empower"
        elif model in litellm.gradient_ai_models:
            custom_llm_provider = "gradient_ai"
        elif model == "*":
            custom_llm_provider = "openai"
        # bytez models
        elif model.startswith("bytez/"):
            custom_llm_provider = "bytez"
        elif model.startswith("gdc/"):
            custom_llm_provider = "gdc"
        elif model.startswith("lemonade/"):
            custom_llm_provider = "lemonade"
        elif model.startswith("heroku/"):
            custom_llm_provider = "heroku"
        # cometapi models
        elif model.startswith("cometapi/"):
            custom_llm_provider = "cometapi"
        elif model.startswith("oci/"):
            custom_llm_provider = "oci"
        elif model.startswith("compactifai/"):
            custom_llm_provider = "compactifai"
        elif model.startswith("ovhcloud/"):
            custom_llm_provider = "ovhcloud"
        elif model.startswith("clarifai/"):
            custom_llm_provider = "clarifai"
        elif model.startswith("amazon_nova"):
            custom_llm_provider = "amazon_nova"
        elif model.startswith("sap/"):
            custom_llm_provider = "sap"

        # Last resort for an otherwise-unknown model: a declarative
        # fallback-generalization routing rule (e.g. routes future claude-* to anthropic).
        # Exact provider matches above always win; this only runs on a miss.
        if not custom_llm_provider:
            custom_llm_provider = match_routing_generalization(model)

        if not custom_llm_provider:
            if litellm.suppress_debug_info is False:
                print()  # noqa: T201
                print(  # noqa: T201
                    "\033[1;31mProvider List: https://docs.litellm.ai/docs/providers\033[0m"
                )
                print()  # noqa: T201
            error_str = f"LLM Provider NOT provided. Pass in the LLM provider you are trying to call. You passed model={model}\n Pass model as E.g. For 'Huggingface' inference endpoints pass in `completion(model='huggingface/starcoder',..)` Learn more: https://docs.litellm.ai/docs/providers"
            # maps to openai.NotFoundError, this is raised when openai does not recognize the llm
            raise litellm.exceptions.BadRequestError(
                message=error_str,
                model=model,
                response=None,
                llm_provider="",
            )
        if api_base is not None and not isinstance(api_base, str):
            raise Exception(f"api base needs to be a string. api_base={api_base}")
        if dynamic_api_key is not None and not isinstance(dynamic_api_key, str):
            raise Exception(f"dynamic_api_key needs to be a string. dynamic_api_key={dynamic_api_key}")
        return model, custom_llm_provider, dynamic_api_key, api_base
    except Exception as e:
        if isinstance(e, litellm.exceptions.BadRequestError):
            raise e
        else:
            error_str = f"GetLLMProvider Exception - {e}\n\noriginal model: {model}"
            raise litellm.exceptions.BadRequestError(
                message=f"GetLLMProvider Exception - {e}\n\noriginal model: {model}",
                model=model,
                response=None,
                llm_provider="",
            )


def is_registered_custom_provider(custom_llm_provider: str | None) -> bool:
    return any(item["provider"] == custom_llm_provider for item in litellm.custom_provider_map)


def _dashscope_family_chat_config(custom_llm_provider: str) -> "litellm.DashScopeChatConfig":
    if custom_llm_provider == "qwencloud":
        return litellm.QwenCloudChatConfig()
    if custom_llm_provider == "qwen_ai_platform":
        return litellm.QwenAIPlatformChatConfig()
    return litellm.DashScopeChatConfig()


def _get_openai_compatible_provider_info(
    model: str,
    api_base: str | None,
    api_key: str | None,
    dynamic_api_key: str | None,
    litellm_params: GenericLiteLLMParams | None = None,
    *,
    azure_chat_has_explicit_entra: bool = False,
) -> tuple[str, str, str | None, str | None]:
    """
    Returns:
        Tuple[str, str, Optional[str], Optional[str]]:
            model: str
            custom_llm_provider: str
            dynamic_api_key: Optional[str]
            api_base: Optional[str]
    """

    custom_llm_provider = model.split("/", 1)[0]
    model = model.split("/", 1)[1]

    # Check JSON providers FIRST (before hardcoded ones)
    from litellm.llms.openai_like.dynamic_config import create_config_class
    from litellm.llms.openai_like.json_loader import JSONProviderRegistry

    if JSONProviderRegistry.exists(custom_llm_provider):
        provider_config: Final = JSONProviderRegistry.get(custom_llm_provider)
        if provider_config is None:
            raise ValueError(f"Provider {custom_llm_provider} not found")
        config_class: Final = create_config_class(provider_config)
        api_base, dynamic_api_key = config_class().get_model_provider_info(model, api_base, api_key)
        return model, custom_llm_provider, dynamic_api_key, api_base

    if custom_llm_provider == "perplexity":
        # perplexity is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.perplexity.ai
        (
            api_base,
            dynamic_api_key,
        ) = litellm.PerplexityChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "aiohttp_openai":
        return model, "aiohttp_openai", api_key, api_base
    elif custom_llm_provider == "anyscale":
        # anyscale is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.endpoints.anyscale.com/v1
        api_base = api_base or get_secret_str("ANYSCALE_API_BASE") or "https://api.endpoints.anyscale.com/v1"
        dynamic_api_key = api_key or get_secret_str("ANYSCALE_API_KEY")
    elif custom_llm_provider == "deepinfra":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.DeepInfraConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "clf_ai_gateway":
        (
            api_base,  # rebind-ok: resolved base/key are what this function returns, like every branch
            dynamic_api_key,  # rebind-ok: see above
        ) = litellm.ClfAiGatewayConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "empower":
        api_base = api_base or get_secret("EMPOWER_API_BASE") or "https://app.empower.dev/api/v1"
        dynamic_api_key = api_key or get_secret_str("EMPOWER_API_KEY")
    elif custom_llm_provider == "groq":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.GroqChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "bedrock_mantle":
        from litellm.llms.bedrock_mantle.common_utils import split_mantle_region_prefix

        (
            api_base,
            dynamic_api_key,
        ) = litellm.BedrockMantleChatConfig().get_openai_compatible_provider_info(
            api_base, api_key, litellm_params=litellm_params, model=model
        )
        model = split_mantle_region_prefix(model)[1]  # rebind-ok: the prefix is routing only, not a Mantle model id
    elif custom_llm_provider == "nvidia_nim":
        # nvidia_nim is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.endpoints.anyscale.com/v1
        api_base = api_base or get_secret("NVIDIA_NIM_API_BASE") or "https://integrate.api.nvidia.com/v1"
        dynamic_api_key = api_key or get_secret_str("NVIDIA_NIM_API_KEY")
    elif custom_llm_provider == "nvidia_riva":
        # NVIDIA Riva is gRPC-based; api_base must be a host:port like
        # `grpc.nvcf.nvidia.com:443` or `localhost:50051`. There is no
        # public-default endpoint, so we do not fill one in here.
        api_base = api_base or get_secret_str("NVIDIA_RIVA_API_BASE")
        # Fall back to NVIDIA_NIM_API_KEY because users running both NVCF
        # services typically reuse the same nvapi-* key.
        dynamic_api_key = api_key or get_secret_str("NVIDIA_RIVA_API_KEY") or get_secret_str("NVIDIA_NIM_API_KEY")
    elif custom_llm_provider == "soniox":
        api_base = api_base or get_secret_str("SONIOX_API_BASE") or "https://api.soniox.com"
        dynamic_api_key = api_key or get_secret_str("SONIOX_API_KEY")
    elif custom_llm_provider == "zoom_ai":
        api_base = (  # rebind-ok: mirrors sibling provider branches
            api_base or get_secret_str("ZOOM_AI_API_BASE") or ZOOM_AI_DEFAULT_API_BASE
        )
        dynamic_api_key = api_key or get_secret_str("ZOOM_AI_API_KEY")  # rebind-ok: mirrors sibling provider branches
    elif custom_llm_provider == "cerebras":
        api_base = api_base or get_secret("CEREBRAS_API_BASE") or "https://api.cerebras.ai/v1"
        dynamic_api_key = api_key or get_secret_str("CEREBRAS_API_KEY")
    elif custom_llm_provider == "nadir":
        default_nadir_base: Final = get_secret_str("NADIR_API_BASE") or NADIR_DEFAULT_API_BASE
        caller_base: Final = api_base
        api_base = api_base or default_nadir_base  # rebind-ok: mirrors sibling provider branches
        trusted_base: Final = caller_base is None or caller_base.rstrip("/") == default_nadir_base.rstrip("/")
        env_key: Final = get_secret_str("NADIR_API_KEY") if trusted_base else None
        dynamic_api_key = api_key or env_key  # rebind-ok: mirrors sibling provider branches
    elif custom_llm_provider == "baseten":
        # Use BasetenConfig to determine the appropriate API base URL
        if api_base is None:
            api_base = litellm.BasetenConfig.get_api_base_for_model(model)
        else:
            api_base = api_base or get_secret_str("BASETEN_API_BASE") or "https://inference.baseten.co/v1"
        dynamic_api_key = api_key or get_secret_str("BASETEN_API_KEY")
    elif custom_llm_provider == "sambanova":
        api_base = api_base or get_secret("SAMBANOVA_API_BASE") or "https://api.sambanova.ai/v1"
        dynamic_api_key = api_key or get_secret_str("SAMBANOVA_API_KEY")
    elif custom_llm_provider == "meta_llama":
        api_base = api_base or get_secret("LLAMA_API_BASE") or "https://api.llama.com/compat/v1"
        dynamic_api_key = api_key or get_secret_str("LLAMA_API_KEY")
    elif custom_llm_provider == "nebius":
        api_base = litellm.NebiusConfig.get_api_base(api_base)
        dynamic_api_key = litellm.NebiusConfig.get_api_key(api_key)
    elif custom_llm_provider == "ollama":
        api_base = api_base or get_secret("OLLAMA_API_BASE") or "http://localhost:11434"
        dynamic_api_key = api_key or get_secret_str("OLLAMA_API_KEY")
    elif (custom_llm_provider == "ai21_chat") or (custom_llm_provider == "ai21" and model in litellm.ai21_chat_models):
        api_base = api_base or get_secret("AI21_API_BASE") or "https://api.ai21.com/studio/v1"
        dynamic_api_key = api_key or get_secret_str("AI21_API_KEY")
        custom_llm_provider = "ai21_chat"
    elif custom_llm_provider == "volcengine":
        # volcengine is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.endpoints.anyscale.com/v1
        api_base = api_base or get_secret("VOLCENGINE_API_BASE") or "https://ark.cn-beijing.volces.com/api/v3"
        dynamic_api_key = api_key or get_secret_str("VOLCENGINE_API_KEY")
    elif custom_llm_provider == "codestral":
        # codestral is openai compatible, we just need to set this to custom_openai and have the api_base be https://codestral.mistral.ai/v1
        api_base = api_base or get_secret("CODESTRAL_API_BASE") or "https://codestral.mistral.ai/v1"
        dynamic_api_key = api_key or get_secret_str("CODESTRAL_API_KEY")
    elif custom_llm_provider == "hosted_vllm":
        # vllm is openai compatible, we just need to set this to custom_openai
        (
            api_base,
            dynamic_api_key,
        ) = litellm.HostedVLLMChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "llamafile":
        # llamafile is OpenAI compatible.
        (
            api_base,
            dynamic_api_key,
        ) = litellm.LlamafileChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "datarobot":
        # DataRobot is OpenAI compatible.
        (
            api_base,
            dynamic_api_key,
        ) = litellm.DataRobotConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "lm_studio":
        # lm_studio is openai compatible, we just need to set this to custom_openai
        (
            api_base,
            dynamic_api_key,
        ) = litellm.LMStudioChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "deepseek":
        # deepseek is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.deepseek.com/v1
        api_base = api_base or get_secret("DEEPSEEK_API_BASE") or "https://api.deepseek.com/beta"

        dynamic_api_key = api_key or get_secret_str("DEEPSEEK_API_KEY")
    elif custom_llm_provider == "tencent":
        api_base = api_base or get_secret("TENCENT_API_BASE") or "https://tokenhub-intl.tencentcloudmaas.com/v1"

        dynamic_api_key = api_key or get_secret_str("TENCENT_API_KEY")
    elif custom_llm_provider == "fireworks_ai":
        # fireworks is openai compatible, we just need to set this to custom_openai and have the api_base be https://api.fireworks.ai/inference/v1
        (
            api_base,
            dynamic_api_key,
        ) = litellm.FireworksAIConfig().get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)
    elif custom_llm_provider == "azure_ai":
        from litellm.llms.azure.common_utils import has_explicit_azure_entra_credentials

        (
            api_base,
            dynamic_api_key,
            custom_llm_provider,
        ) = litellm.AzureAIStudioConfig().get_openai_compatible_provider_info(
            model,
            api_base,
            api_key,
            custom_llm_provider,
            chat_has_explicit_entra=azure_chat_has_explicit_entra
            or has_explicit_azure_entra_credentials(litellm_params),
        )
    elif custom_llm_provider == "github":
        api_base = (
            api_base
            or get_secret_str("GITHUB_API_BASE")
            or "https://models.inference.ai.azure.com"  # This is github's default base url
        )
        dynamic_api_key = api_key or get_secret_str("GITHUB_API_KEY")
    elif custom_llm_provider == "litellm_proxy":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.LiteLLMProxyChatConfig().get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)

    elif custom_llm_provider == "mistral":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.MistralConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "jina_ai":
        (
            custom_llm_provider,
            api_base,
            dynamic_api_key,
        ) = litellm.JinaAIEmbeddingConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "xai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.XAIChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "bigmodel":
        from litellm.llms.bigmodel.common_utils import get_bigmodel_api_key, get_bigmodel_url

        (
            api_base,  # rebind-ok: existing provider-resolution pipeline resolves the API base in place
            dynamic_api_key,  # rebind-ok: existing provider-resolution pipeline resolves the API key in place
        ) = get_bigmodel_url(api_base, "chat"), get_bigmodel_api_key(api_key)
    elif custom_llm_provider == "zai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.ZAIChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "together_ai":
        api_base = api_base or get_secret_str("TOGETHER_AI_API_BASE") or "https://api.together.ai/v1"
        dynamic_api_key = api_key or _get_together_ai_api_key()
    elif custom_llm_provider == "friendliai":
        api_base = api_base or get_secret("FRIENDLI_API_BASE") or "https://api.friendli.ai/serverless/v1"
        dynamic_api_key = api_key or get_secret_str("FRIENDLIAI_API_KEY") or get_secret_str("FRIENDLI_TOKEN")
    elif custom_llm_provider == "galadriel":
        api_base = api_base or get_secret("GALADRIEL_API_BASE") or "https://api.galadriel.com/v1"
        dynamic_api_key = api_key or get_secret_str("GALADRIEL_API_KEY")
    elif custom_llm_provider == "github_copilot":
        from litellm.llms.github_copilot.app_auth import app_config
        from litellm.llms.github_copilot.common_utils import DEFAULT_GITHUB_COPILOT_API_BASE
        from litellm.llms.github_copilot.per_user_auth import (
            github_copilot_per_user_credential_name,
            github_copilot_user_session_from,
        )

        user_session: Final = github_copilot_user_session_from(
            cast("dict[str, object]", litellm_params)  # cast-ok: litellm_params arrives as an untyped request dict
        )
        github_app: Final = app_config(litellm_params) if user_session is None else None
        if user_session is not None:
            api_base = user_session.api_base  # rebind-ok: resolves provider args in place
            dynamic_api_key = user_session.token  # rebind-ok: resolves provider args in place
        elif github_app is not None:
            api_base = github_app.api_base  # rebind-ok: resolves provider args in place
            dynamic_api_key = None  # rebind-ok: token resolution runs in the request wrapper
        elif (
            github_copilot_per_user_credential_name(
                cast("dict[str, object]", litellm_params)  # cast-ok: untyped params dict
            )
            is not None
        ):
            # per-user deployments resolve no token at provider-info time; the
            # caller's session supplies base + key per request
            api_base = api_base or DEFAULT_GITHUB_COPILOT_API_BASE  # rebind-ok: resolves provider args in place
            dynamic_api_key = None  # rebind-ok: resolves provider args in place
        else:
            (
                api_base,  # rebind-ok: resolves provider args in place
                dynamic_api_key,  # rebind-ok: resolves provider args in place
                custom_llm_provider,  # rebind-ok: resolves provider args in place
            ) = litellm.GithubCopilotConfig().get_openai_compatible_provider_info(
                model, api_base, api_key, custom_llm_provider
            )
    elif custom_llm_provider == "chatgpt":
        (
            api_base,
            dynamic_api_key,
            custom_llm_provider,
        ) = litellm.ChatGPTConfig().get_openai_compatible_provider_info(
            model, api_base, api_key, custom_llm_provider, litellm_params
        )
    elif custom_llm_provider == "novita":
        api_base = api_base or get_secret("NOVITA_API_BASE") or "https://api.novita.ai/v3/openai"
        dynamic_api_key = api_key or get_secret_str("NOVITA_API_KEY")
    elif custom_llm_provider == "snowflake":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.SnowflakeConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "gradient_ai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.GradientAIConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "featherless_ai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.FeatherlessAIConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "nscale":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.NscaleConfig().get_openai_compatible_provider_info(api_base=api_base, api_key=api_key)
    elif custom_llm_provider == "heroku":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.HerokuChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider in ("dashscope", "qwencloud", "qwen_ai_platform"):
        (
            api_base,
            dynamic_api_key,
        ) = _dashscope_family_chat_config(custom_llm_provider).get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "modelscope":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.ModelScopeChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "moonshot":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.MoonshotChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    # publicai is now handled by JSON config (see litellm/llms/openai_like/providers.json)
    elif custom_llm_provider == "docker_model_runner":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.DockerModelRunnerChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "v0":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.V0ChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "morph":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.MorphChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "opencode_go":
        from litellm.llms.opencode.common_utils import go_api_base, go_api_key

        return model, custom_llm_provider, go_api_key(api_key), go_api_base(api_base, model)
    elif custom_llm_provider == "opencode":
        from litellm.llms.opencode.common_utils import opencode_api_base, opencode_api_key

        return model, custom_llm_provider, opencode_api_key(api_key), opencode_api_base(api_base, model=model)
    elif custom_llm_provider == "lambda_ai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.LambdaAIChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "inception":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.InceptionChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "hyperbolic":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.HyperbolicChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "vercel_ai_gateway":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.VercelAIGatewayConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "edenai":
        api_base = litellm.EdenAIChatConfig.get_api_base(api_base)  # rebind-ok: chain resolves in place
        dynamic_api_key = litellm.EdenAIChatConfig.get_api_key(api_key)  # rebind-ok: chain resolves in place
    elif custom_llm_provider == "fal_ai":
        dynamic_api_key = litellm.FalAIChatConfig.get_api_key(api_key)  # rebind-ok: chain resolves in place
    elif custom_llm_provider == "aiml":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.AIMLChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "wandb":
        api_base = api_base or get_secret("WANDB_API_BASE") or "https://api.inference.wandb.ai/v1"
        dynamic_api_key = api_key or get_secret_str("WANDB_API_KEY")
    elif custom_llm_provider == "lemonade":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.LemonadeChatConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "clarifai":
        (
            api_base,
            dynamic_api_key,
        ) = litellm.ClarifaiConfig().get_openai_compatible_provider_info(api_base, api_key)
    elif custom_llm_provider == "ragflow":
        full_model: Final = f"ragflow/{model}"
        (
            api_base,
            dynamic_api_key,
            _,
        ) = litellm.RAGFlowConfig().get_openai_compatible_provider_info(full_model, api_base, api_key, "ragflow")
        model = full_model
    elif custom_llm_provider == "langgraph":
        # LangGraph is a custom provider, just need to set api_base
        api_base = api_base or get_secret_str("LANGGRAPH_API_BASE") or "http://localhost:2024"
        dynamic_api_key = api_key or get_secret_str("LANGGRAPH_API_KEY")
    elif custom_llm_provider == "manus":
        # Manus is OpenAI compatible for responses API
        api_base = api_base or get_secret_str("MANUS_API_BASE") or "https://api.manus.im"
        dynamic_api_key = api_key or get_secret_str("MANUS_API_KEY")
    elif custom_llm_provider == "gigachat":
        api_base = api_base or get_secret_str("GIGACHAT_API_BASE") or "https://gigachat.devices.sberbank.ru/api/v1"
        dynamic_api_key = api_key or get_secret_str("GIGACHAT_API_KEY")

    if api_base is not None and not isinstance(api_base, str):
        raise Exception(f"api base needs to be a string. api_base={api_base}")
    if dynamic_api_key is not None and not isinstance(dynamic_api_key, str):
        raise Exception(f"dynamic_api_key needs to be a string. dynamic_api_key={dynamic_api_key}")
    if dynamic_api_key is None and api_key is not None:
        dynamic_api_key = api_key
    return model, custom_llm_provider, dynamic_api_key, api_base


def get_provider_affinity_header(api_base: str | None) -> str | None:
    return "x-opencode-session" if is_opencode_api_base(api_base) else None
