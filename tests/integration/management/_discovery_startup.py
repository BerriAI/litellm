"""A store that reads credentials the way the started proxy does, for tests of discovery once it is turned on."""

from functools import partial
from typing import Final

from litellm.proxy.agent_discovery.startup import credential_lookup
from tests.integration.management import _discovery

isolated_store: Final = partial(_discovery.isolated_store, credential_lookup(lambda: None))
