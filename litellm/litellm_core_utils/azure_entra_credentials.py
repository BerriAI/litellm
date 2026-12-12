from litellm.litellm_core_utils.core_helpers import SupportsGet, str_param


def has_explicit_azure_entra_credentials(params: SupportsGet | None) -> bool:
    return params is not None and (
        params.get("azure_ad_token_provider") is not None
        or bool(str_param(params, "azure_ad_token"))
        or all(str_param(params, field) for field in ("tenant_id", "client_id", "client_secret"))
    )
