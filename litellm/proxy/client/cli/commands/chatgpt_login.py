import secrets
import webbrowser
from collections.abc import Callable
from typing import Final
from urllib.parse import urlencode

import click

from litellm.llms.chatgpt.authenticator import Authenticator
from litellm.llms.chatgpt.common_utils import CHATGPT_AUTH_BASE, CHATGPT_CLIENT_ID, GetAccessTokenError

from .pkce_login import LOGIN_TIMEOUT_SECONDS, CallbackDenied, LoopbackServer, PkceFailure, pkce_pair


def login(open_browser: Callable[[str], bool] = webbrowser.open) -> None:
    state: Final = secrets.token_urlsafe(32)
    verifier, challenge = pkce_pair()
    try:
        with LoopbackServer(
            state,
            callback_path="/auth/callback",
            callback_message="Return to the terminal to check your ChatGPT sign-in.",
        ) as server:
            redirect_uri: Final = server.redirect_uri
            query: Final = urlencode(
                {
                    "client_id": CHATGPT_CLIENT_ID,
                    "response_type": "code",
                    "redirect_uri": redirect_uri,
                    "scope": "openid profile email offline_access",
                    "code_challenge": challenge,
                    "code_challenge_method": "S256",
                    "state": state,
                    "id_token_add_organizations": "true",
                    "codex_cli_simplified_flow": "true",
                }
            )
            url: Final = f"{CHATGPT_AUTH_BASE}/oauth/authorize?{query}"
            click.echo("Waiting for ChatGPT sign-in in your browser")
            if not open_browser(url):
                click.echo(f"Open this URL on this computer to sign in to ChatGPT\n{url}")
            outcome: Final = server.wait(LOGIN_TIMEOUT_SECONDS)
    except OSError as exc:
        raise click.ClickException(f"Could not start ChatGPT browser login. {exc}") from exc

    if isinstance(outcome, PkceFailure):
        raise click.ClickException(outcome.reason)
    if isinstance(outcome, CallbackDenied):
        raise click.ClickException("ChatGPT sign-in was not approved")
    auth: Final = Authenticator()
    try:
        auth.finish_browser_login(outcome.code, verifier, redirect_uri)
    except GetAccessTokenError as exc:
        raise click.ClickException(f"ChatGPT token exchange failed (HTTP {exc.status_code})") from exc
    except OSError as exc:
        raise click.ClickException(f"Could not save ChatGPT credentials to {auth.auth_file}") from exc
    click.echo(f"ChatGPT credentials saved to {auth.auth_file}")
