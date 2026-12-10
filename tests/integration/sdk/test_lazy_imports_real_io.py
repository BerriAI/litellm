import os
import subprocess
import sys
from typing import Final

import pytest

import litellm
import litellm.utils
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter


def test_import_litellm_does_not_load_fastapi_or_bpe_table():
    result: Final = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, litellm; print(','.join(m for m in ('fastapi','starlette','litellm.proxy.proxy_cli','litellm.litellm_core_utils.default_encoding','openai.types.realtime') if m in sys.modules))",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )

    assert result.stdout.strip() == ""


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param(
            "import sys, litellm\n"
            "loaded_at_import = 'litellm.fine_tuning.main' in sys.modules\n"
            "from litellm import create_fine_tuning_job\n"
            "print(loaded_at_import, create_fine_tuning_job.__module__ in sys.modules)\n",
            "False True",
            id="fine_tuning_entry_points",
        ),
        pytest.param(
            "import sys, litellm\n"
            "lazy = ('litellm.messages.dispatch', 'litellm.anthropic_interface')\n"
            "loaded_at_import = [name for name in lazy if name in sys.modules]\n"
            "from litellm import anthropic, anthropic_messages\n"
            "print(loaded_at_import, [name for name in lazy if name not in sys.modules])\n",
            "[] []",
            id="anthropic_messages_entry_points",
        ),
        pytest.param(
            "import sys, litellm\n"
            "lazy = 'litellm.llms.oci.chat.transformation'\n"
            "loaded_at_import = lazy in sys.modules\n"
            "from litellm.types.utils import LlmProviders\n"
            "from litellm.utils import ProviderConfigManager\n"
            "config = ProviderConfigManager.get_provider_chat_config('any-model', LlmProviders.OCI)\n"
            "print(loaded_at_import, type(config) is sys.modules[lazy].OCIChatConfig)\n",
            "False True",
            id="oci_chat_config",
        ),
        pytest.param(
            "import sys, litellm\n"
            "provider_modules = ('litellm.files.main', 'litellm.llms.azure.files.handler', 'litellm.llms.bedrock.files.handler')\n"
            "loaded_at_import = [name for name in provider_modules if name in sys.modules]\n"
            "from litellm import create_file\n"
            "import litellm.files.main\n"
            "print(loaded_at_import, create_file is litellm.files.main.create_file, litellm.afile_content.__module__)\n",
            "[] True litellm.files.main",
            id="files_entry_points",
        ),
        pytest.param(
            "import sys, litellm\n"
            "loaded_at_import = sorted(name for name in sys.modules if name.startswith('litellm.router'))\n"
            "from litellm import Router\n"
            "import litellm.router\n"
            "router = Router(model_list=[{'model_name': 'm', 'litellm_params': {'model': 'openai/m', 'api_key': 'k'}}])\n"
            "print(loaded_at_import, Router is litellm.router.Router, router.get_model_names())\n",
            "[] True ['m']",
            id="router",
        ),
        pytest.param(
            "import sys, litellm\n"
            "loaded_at_import = sorted(name for name in sys.modules if name.startswith('openai.resources'))\n"
            "from litellm.llms.openai.completion.utils import as_create_arguments\n"
            "print(loaded_at_import, as_create_arguments({'model': 'm', 'prompt': 'p', 'top_k': 5}))\n",
            "[] {'model': 'm', 'prompt': 'p', 'extra_body': {'top_k': 5}}",
            id="openai_text_completion_keywords",
        ),
    ],
)
def test_lazy_names_load_their_modules_on_first_access(script: str, expected: str):
    result: Final = run_child_interpreter(
        script,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == expected


def test_requests_loads_only_when_otlp_export_skips_tls_verification():
    result: Final = run_child_interpreter(
        "import sys, litellm\n"
        "loaded_at_import = 'requests' in sys.modules\n"
        "from litellm.integrations.otel.plumbing.otlp_tls import resolve_otlp_http_tls\n"
        "verified = resolve_otlp_http_tls('TRACES')\n"
        "loaded_when_verifying = 'requests' in sys.modules\n"
        "litellm.ssl_verify = False\n"
        "session = resolve_otlp_http_tls('TRACES').session\n"
        "import requests\n"
        "adapter = session.get_adapter('https://collector.example')\n"
        "request = requests.Request('GET', 'https://collector.example').prepare()\n"
        "pool = adapter.get_connection_with_tls_context(request, verify=True)\n"
        "adapter.cert_verify(pool, request.url, True, None)\n"
        "print(loaded_at_import, loaded_when_verifying, verified.session, type(session) is requests.Session, pool.cert_reqs)\n",
        env={
            key: value
            for key, value in {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYDANTIC_DISABLE_PLUGINS": "1"}.items()
            if key not in ("SSL_VERIFY", "SSL_CERT_FILE") and not key.startswith("OTEL_EXPORTER_OTLP_")
        },
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == "False False None True CERT_NONE"
