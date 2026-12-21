import os
import shlex
import shutil
import sys
from pathlib import Path
from typing import Final

import click

from litellm.litellm_core_utils.private_json import write_private_bytes


def _profile_script() -> Path:
    return Path.home() / ".litellm" / "antigravity.sh"


def _shell_profiles() -> tuple[Path, ...]:
    home: Final = Path.home()
    shell: Final = Path(os.environ.get("SHELL", "")).name
    if shell == "zsh":
        return (Path(os.environ.get("ZDOTDIR") or home) / ".zshrc",)
    if shell == "bash":
        login_profiles: Final = tuple(home / name for name in (".bash_profile", ".bash_login", ".profile"))
        return (home / ".bashrc", next((path for path in login_profiles if path.is_file()), home / ".bash_profile"))
    raise click.ClickException("Automatic setup for plain agy supports Bash and Zsh.")


def _install_hook(profile: Path, script: str) -> None:
    hook: Final = f"""
function agy {{
    (
        set +x
        if [ -f {script} ]; then
            . {script} || exit $?
        fi
        if [ -n "${{_LITELLM_AGY_SUBSCRIPTION_URL:-}}" ]; then
            unset LITELLM_PROXY_API_KEY
            REQUESTS_CA_BUNDLE="${{REQUESTS_CA_BUNDLE:-${{AGY_CA_CERT:-}}}}" "$_LITELLM_AGY_LITE" configure antigravity --auth subscription --gateway-url "$_LITELLM_AGY_SUBSCRIPTION_URL" -- "$@"
            exit $?
        fi
        command agy "$@"
    )
}}
""".encode()
    if profile.exists() and hook.strip() in profile.read_bytes():
        return
    with profile.open("ab") as stream:
        stream.write(hook)


def _quoted_lite_command() -> str:
    companion: Final = Path(sys.executable).with_name("lite")
    return shlex.quote(str(companion) if companion.is_file() else shutil.which("lite") or "lite")


def _export_ca(name: str, path: str | None) -> str:
    return f"export {name}={shlex.quote(str(Path(path).absolute()))}\n" if path else ""


def save_antigravity_profile(login_url: str, gateway: str, model: str) -> None:
    lite: Final = _quoted_lite_command()
    ca: Final = os.environ.get("AGY_LLM_GATEWAY_CA_CERT")
    trust: Final = _export_ca("AGY_LLM_GATEWAY_CA_CERT", ca)
    auth_trust: Final = 'REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$AGY_LLM_GATEWAY_CA_CERT}" ' if ca else ""
    config: Final = (
        f"unset CLOUD_CODE_URL\n{trust}AGY_LLM_GATEWAY_API_KEY=$({auth_trust}{lite} "
        f"--base-url {shlex.quote(login_url)} auth print-token) || return $?\n"
        '[ -n "$AGY_LLM_GATEWAY_API_KEY" ] || return 1\n'
        "export AGY_LLM_GATEWAY_API_KEY\n"
        f"export AGY_LLM_GATEWAY_URL={shlex.quote(gateway)}\n"
        f"export AGY_LLM_GATEWAY_MODELS={shlex.quote(model)}\n"
        "export AGY_LLM_GATEWAY_WIRE_PROTOCOL=genai\n"
    )
    _save_profile(config)


def save_antigravity_subscription_profile(gateway: str) -> None:
    lite: Final = _quoted_lite_command()
    trust: Final = _export_ca("AGY_CA_CERT", os.environ.get("AGY_CA_CERT"))
    _save_profile(
        "unset AGY_LLM_GATEWAY_URL AGY_LLM_GATEWAY_API_KEY AGY_LLM_GATEWAY_MODELS "
        "AGY_LLM_GATEWAY_WIRE_PROTOCOL AGY_LLM_GATEWAY_CA_CERT\n"
        f"{trust}_LITELLM_AGY_SUBSCRIPTION_URL={shlex.quote(gateway)}\n_LITELLM_AGY_LITE={lite}\n"
    )


def _save_profile(config: str) -> None:
    profiles: Final = _shell_profiles()
    script_path: Final = _profile_script()
    try:
        for profile in profiles:
            _install_hook(profile, shlex.quote(str(script_path)))
        write_private_bytes(str(script_path), config.encode())
    except OSError as error:
        raise click.ClickException("Could not save Antigravity setup to your shell profile.") from error


def remove_antigravity_profile() -> None:
    try:
        _profile_script().unlink(missing_ok=True)
    except OSError as error:
        raise click.ClickException("Could not remove the saved Antigravity setup.") from error
