import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Final

from litellm.proxy.common_utils.load_config_utils import LAST_GOOD_CONFIG_DIR_ENV, LAST_GOOD_CONFIG_KEY_ENV
from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR
from litellm.proxy.rust_forward.mode import Supervised, supervised_environment
from litellm.proxy.server_listener import AssignedPort
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

RUNTIME: Final = str(Path(__file__).resolve().parents[3] / "litellm" / "runtime")


def _run_child(source: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-c", textwrap.dedent(source), RUNTIME],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_backend_launcher_exports_the_store_without_loading_litellm(tmp_path: Path) -> None:
    launched: Final = _run_child(
        """\
        import os, sys
        sys.path.insert(0, sys.argv[1])
        from backend.launch import main
        def serve(argv):
            directory = os.environ["LITELLM_CONFIG_BUCKET_LAST_GOOD_DIR"]
            print("litellm" in sys.modules, directory, os.path.isdir(directory))
        main(("--workers", "2"), serve=serve)
        """,
        {**os.environ, "LITELLM_CONFIG_BUCKET_NAME": "litellm-configs", "TMPDIR": str(tmp_path)},
    )
    assert launched.returncode == 0, launched.stderr
    litellm_loaded, directory, directory_existed = launched.stdout.split()
    assert (litellm_loaded, directory_existed) == ("False", "True")
    assert not os.path.exists(directory)


def test_a_uvicorn_worker_reimports_the_backend_launcher_without_loading_litellm() -> None:
    reimported: Final = _run_child(
        """\
        import runpy, sys
        sys.path.insert(0, sys.argv[1])
        runpy.run_module("backend.launch", run_name="__mp_main__", alter_sys=True)
        print("litellm" in sys.modules)
        """,
        dict(os.environ),
    )
    assert reimported.returncode == 0, reimported.stderr
    assert reimported.stdout.strip() == "False"


def test_a_gateway_without_a_bucket_config_never_loads_the_last_good_store_code() -> None:
    database_env: Final = {
        "DATABASE_HOST": "db.internal",
        "DATABASE_PORT": "5432",
        "DATABASE_USER": "litellm_pool",
        "DATABASE_NAME": "litellm",
        "DATABASE_PASSWORD": "<DATABASE_PASSWORD>",
    }
    left_out: Final = (
        "LITELLM_CONFIG_BUCKET_NAME",
        "DATABASE_URL",
        "IAM_TOKEN_DB_AUTH",
        "AZURE_POSTGRESQL_AUTH",
        "DATABASE_HOST_READ_REPLICA",
        PGBOUNCER_POOLED_ENV_VAR,
    )
    served: Final = _run_child(
        """\
        import sys
        sys.path.insert(0, sys.argv[1])
        from gateway.launch import main
        main(
            ("--workers", "2"),
            serve=lambda argv: print("litellm.proxy.common_utils.load_config_utils" in sys.modules),
        )
        """,
        {
            **{name: value for name, value in os.environ.items() if name not in left_out},
            **database_env,
            "LITELLM_RUST_FIRST": "false",
        },
    )
    assert served.returncode == 0, served.stderr
    assert served.stdout.splitlines()[-1] == "False"


def test_workers_of_the_server_the_rust_supervisor_starts_inherit_a_last_good_store() -> None:
    served: Final = _run_child(
        """\
        import os, sys
        sys.path.insert(0, sys.argv[1])
        supervisor_stdin, _kept_open = os.pipe()
        os.dup2(supervisor_stdin, 0)
        from gateway.launch import main
        from litellm.proxy.common_utils.load_config_utils import last_good_bucket_config_store
        def serve(argv):
            store = last_good_bucket_config_store(os.environ)
            print("store:", store is not None and os.path.isdir(store.directory))
        main(("--workers", "2"), serve=serve)
        """,
        {
            **{
                name: value
                for name, value in os.environ.items()
                if name not in (LAST_GOOD_CONFIG_DIR_ENV, LAST_GOOD_CONFIG_KEY_ENV)
            },
            "LITELLM_CONFIG_BUCKET_NAME": "litellm-configs",
            **supervised_environment(Supervised(AssignedPort(45556), "*")),
        },
    )
    assert served.returncode == 0, served.stderr
    assert "store: True" in served.stdout.splitlines()


def test_the_store_directory_outlives_a_forked_worker_and_goes_away_with_its_creator() -> None:
    result: Final = run_child_interpreter(
        textwrap.dedent(
            """\
            import os, sys
            from litellm.proxy.common_utils.load_config_utils import export_last_good_bucket_config_store
            store = export_last_good_bucket_config_store({"LITELLM_CONFIG_BUCKET_NAME": "litellm-configs"})
            worker = os.fork()
            if worker == 0:
                sys.exit(0)
            os.waitpid(worker, 0)
            print(store.directory, os.path.isdir(store.directory))
            """
        ),
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    directory, present_after_worker_exit = result.stdout.split()
    assert present_after_worker_exit == "True"
    assert not os.path.exists(directory)
