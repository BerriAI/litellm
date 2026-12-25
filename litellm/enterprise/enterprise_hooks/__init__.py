from typing import Dict, Type

from litellm_enterprise.proxy.hooks.managed_files import PROXY_LiteLLMManagedFiles
from litellm_enterprise.proxy.hooks.managed_vector_stores import (
    PROXY_LiteLLMManagedVectorStores,
)

from litellm.integrations.custom_logger import CustomLogger

ENTERPRISE_PROXY_HOOKS: Dict[str, Type[CustomLogger]] = {
    "managed_files": PROXY_LiteLLMManagedFiles,
    "managed_vector_stores": PROXY_LiteLLMManagedVectorStores,
}
