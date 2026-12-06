from collections.abc import Sequence
from html import escape
from typing import Final

from litellm.constants import CLI_JWT_EXPIRATION_HOURS
from litellm.proxy.auth.hosted_grant import HostedGrant


def _consent_description(grant: HostedGrant | None) -> str:
    if grant is HostedGrant.RESOURCES:
        return (
            "Moyai can use your team's models, call permitted MCP tools, read and upload skills under your "
            "Gateway role, and message permitted A2A agents. Signing out stops the credential from being renewed."
        )
    if grant is HostedGrant.MODELS:
        return "Moyai can use your team's models. Signing out stops the credential from being renewed."
    return (
        f"Approving issues it a personal credential that expires within {CLI_JWT_EXPIRATION_HOURS} hours. "
        "<code>lite logout</code> stops it from being renewed."
    )


def _form_content(
    client_origin: str, user_id: str, hosted_grant: HostedGrant | None, *, choose_team_only: bool
) -> tuple[str, str, str]:
    if choose_team_only:
        return (
            "Choose a team for Moyai",
            f"<p>You’re signed in as <strong>{escape(user_id)}</strong>. Choose the team to use in Moyai.</p>",
            '<button type="submit" class="approve">Continue</button>',
        )
    client: Final = "A command-line client" if hosted_grant is None else "Moyai"
    return (
        "Authorize CLI access" if hosted_grant is None else "Authorize Moyai access",
        f"<p>{client} at <code>{escape(client_origin)}</code> wants to call LiteLLM as "
        f"<strong>{escape(user_id)}</strong>.</p>"
        f"<p>{_consent_description(hosted_grant)} Only approve if you started this sign-in yourself.</p>",
        '<button type="submit" name="decision" value="deny" class="deny">Deny</button>'
        '<button type="submit" name="decision" value="approve" class="approve">Approve</button>',
    )


def render_native_client_consent_page(
    *,
    client_origin: str,
    user_id: str,
    teams: Sequence[tuple[str, str]],
    flow_handle: str,
    complete_url: str,
    hosted_grant: HostedGrant | None = None,
    choose_team_only: bool = False,
) -> str:
    title, description, actions = _form_content(client_origin, user_id, hosted_grant, choose_team_only=choose_team_only)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="referrer" content="no-referrer">
<title>{title} - LiteLLM</title>
<style>
body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
    background-color: #f8fafc;
    margin: 0;
    padding: 20px;
    display: flex;
    justify-content: center;
    align-items: center;
    min-height: 100vh;
    color: #1e293b;
}}
.container {{
    background-color: #fff;
    padding: 40px;
    border-radius: 8px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
    width: 450px;
    max-width: 100%;
}}
h1 {{ margin: 0 0 16px; font-size: 24px; font-weight: 600; }}
p {{ margin: 0 0 12px; line-height: 1.5; }}
code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; }}
label {{ display: block; margin: 16px 0 6px; font-weight: 600; }}
select {{ width: 100%; padding: 8px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 14px; }}
.actions {{ display: flex; gap: 12px; margin-top: 24px; }}
button {{ flex: 1; padding: 10px; border-radius: 6px; font-size: 15px; cursor: pointer; border: 1px solid #cbd5e1; }}
.approve {{ background: #2563eb; color: #fff; border-color: #2563eb; }}
.deny {{ background: #fff; color: #1e293b; }}
</style>
</head>
<body>
<div class="container">
<h1>{title}</h1>
{description}
<form method="post" action="{escape(complete_url)}">
<input type="hidden" name="flow" value="{escape(flow_handle)}">
{team_select_field(teams, require_choice=choose_team_only)}
<div class="actions">{actions}</div>
</form>
</div>
</body>
</html>
"""


def team_select_field(teams: Sequence[tuple[str, str]], *, require_choice: bool = False) -> str:
    if not teams:
        return ""
    if len(teams) == 1:
        team_id, team_label = teams[0]
        return (
            f'<input type="hidden" name="team_id" value="{escape(team_id)}">'
            f"<p>Requests are attributed to team <strong>{escape(team_label)}</strong>.</p>"
        )
    placeholder: Final = '<option value="" disabled selected>Choose a team</option>' if require_choice else ""
    options: Final = "".join(
        f'<option value="{escape(team_id)}">{escape(team_label)}</option>' for team_id, team_label in teams
    )
    required: Final = " required" if require_choice else ""
    return (
        '<label for="team_id">Attribute requests to team</label>'
        f'<select id="team_id" name="team_id"{required}>{placeholder}{options}</select>'
    )
