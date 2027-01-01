# LiteLLM for VS Code

Use GitHub Copilot Chat through your company's [LiteLLM AI Gateway](https://docs.litellm.ai). Sign in with SSO, pick from the models your team is allowed to use, and see what each request cost. Every request goes to your gateway, so its routing, fallbacks, guardrails, budgets, and spend tracking apply as usual

## After you install

1. The Get started page opens. Click **Sign in** and approve the sign-in in your browser, then pick the team to bill. If your admin did not set the gateway for you, VS Code asks for its address once
2. If your gateway has models that run on a GitHub Copilot seat, click **Connect Copilot seat**. The code is copied to your clipboard and GitHub's device page opens, so paste it and authorize
3. Open Copilot Chat and pick one of your gateway's models in the model picker. Each model's input and output price per 1M tokens is in the Pricing column of the Language Models editor (`Chat: Manage Language Models`) and in the model's hover

The status bar then shows who is signed in and the budget that runs out first, for example `LiteLLM $63.40 / $200`. When you signed in to a team it shows the team's budget (and with a virtual key, the key's own budget when that runs out first), since the gateway does not apply your personal budget to team requests unless the admin turned on `apply_user_budget_to_team_keys`. When that setting is on, the status bar still shows the team's budget, but a request your personal budget stops says so with your personal spend and limit, and View budget details lists every budget the extension read and marks the one that stopped your last request. Click it to see budget details, connect your Copilot seat, refresh the models, open Get started again, show the log, or sign out

## For platform admins

Push one JSON policy to every machine with your MDM tool. The extension reads it from a machine-wide place that standard users cannot change

| OS | Where the policy goes | Who can change it |
| --- | --- | --- |
| macOS | File `/Library/Application Support/LiteLLM/vscode-policy.json` | Users in the admin group |
| Windows | Registry value `Policy` (REG_SZ) under `HKLM\SOFTWARE\Policies\LiteLLM\VSCode` | Administrators |
| Linux | File `/etc/litellm/vscode-policy.json` | root |

On Windows the policy is a registry value rather than a file, because standard users can create folders under `C:\ProgramData`. Intune and Group Policy can both push a registry value. The extension reads it with Windows PowerShell's registry access, so it still works when registry editing tools are turned off for users. The script uses only cmdlets, so it also runs in the Constrained Language Mode that AppLocker and WDAC enforce. A machine that blocks PowerShell must allow it, or the policy does not apply and the LiteLLM log says so. When PowerShell cannot start, does not answer within 30 seconds, or is stopped (for example by antivirus) before it answers, the policy this window read before stays in force. Only an answer from the script saying the registry value exists but cannot be read blocks requests. The value holds the same JSON as the file on the other systems, so one JSON works everywhere. To set it by hand from an elevated PowerShell, with the JSON saved as `vscode-policy.json`

```powershell
New-Item -Path 'HKLM:\SOFTWARE\Policies\LiteLLM\VSCode' -Force | Out-Null
Set-ItemProperty -Path 'HKLM:\SOFTWARE\Policies\LiteLLM\VSCode' -Name Policy -Type String -Value (Get-Content -Raw .\vscode-policy.json)
```

A complete example

```json
{
  "litellm.gatewayUrl": "https://litellm.example.com",
  "litellm.signIn": "sso",
  "litellm.lockConnection": true,
  "litellm.connectCopilotSeat": true,
  "litellm.hideModelsOutsideGateway": true,
  "litellm.organization": "Platform Engineering"
}
```

`litellm.gatewayUrl` is the gateway every developer signs in to, so nobody types a URL. `litellm.signIn` is `sso` for browser sign-in or `key` for a pasted virtual key. `litellm.lockConnection` makes the extension talk only to that gateway, and a provider group someone adds by hand for any other address is refused with a message that names your organization and the allowed URL. `litellm.connectCopilotSeat` turns the offer to connect a GitHub Copilot seat after sign-in on or off. `litellm.organization` is the name shown as "set by ..." next to the gateway in the status bar tooltip

Policy values win over the user's own settings. On macOS and Linux a change to the file is picked up at once when its folder already existed when VS Code started, and otherwise the next time a VS Code window gets focus or within a minute. On Windows a change to the registry value is picked up when a VS Code window gets focus (at most once every 30 seconds) or within 5 minutes. `LiteLLM: Refresh Models` and a reload of the window always read the policy again. A policy that is there but cannot be read, is not valid JSON (a trailing comma counts), is not a JSON object, or has a bad value for one of the keys above (for example `"litellm.lockConnection": "true"` as a string, or `litellm.lockConnection` without `litellm.gatewayUrl`) stops the extension from sending anything to any gateway until an admin fixes it. The status bar and the Language Models editor say which key is wrong and why. A window that already listed its gateway's models keeps showing them, and a chat request on one of them fails with that reason without sending anything. A window that had not listed any models before the push shows the reason only in the status bar and the Language Models editor, because VS Code then has no LiteLLM model to send a chat to. A key that looks like one of the keys that decide where requests go or how developers sign in (`litellm.gatewayUrl`, `litellm.signIn`, `litellm.lockConnection`, `litellm.connectCopilotSeat`) blocks the same way, and the message names the key it looks like. Looks like means that after ignoring case and any `_`, `-`, or `.` after `litellm`, the key is at most two edits away, where a swap of two neighboring letters counts as one edit, so `litellm.lockconnection`, `litellm.lock_connection`, and `litellm.lockConnectoin` all block. A nested `{"litellm": {"lockConnection": true}}` object blocks too, with a message saying the keys must use the flat `litellm.<name>` form. Any other key the extension does not know, including lookalikes of `litellm.organization` and `litellm.hideModelsOutsideGateway`, is only noted in the LiteLLM output channel (`LiteLLM: Show Log`). That way a broken push never quietly unlocks the connection. A file saved with a UTF-8 byte order mark reads fine

`litellm.hideModelsOutsideGateway` is accepted, but an extension cannot hide the models VS Code and GitHub ship with. Hide them through your GitHub Copilot organization policy or VS Code's own enterprise policies, which your MDM tool can push too. VS Code does not let third-party extensions add entries to its enterprise policy list, which is why this extension reads its own file

Without a policy file the same three user settings exist in VS Code's settings: `litellm.gatewayUrl`, `litellm.signIn` (default `sso`), and `litellm.connectCopilotSeat` (default on). They are machine-wide settings, so a workspace cannot point the extension at another gateway

## Sign-in

With `sso`, `LiteLLM: Sign In` opens your gateway's sign-in page in the browser and gets the answer back on a local address on your own machine (`http://127.0.0.1`). The sign-in is kept in VS Code's secret storage and renewed in the background before it runs out, so a developer only signs in again after about two weeks without using VS Code, or when an admin revokes the session. `LiteLLM: Sign Out` revokes it on the gateway and forgets it. SSO sign-in needs an https gateway URL, and plain http is only accepted for a gateway on your own machine (`localhost`, `127.0.0.1`, or `::1`), so tokens never cross the network unencrypted. A plain http gateway that has no SSO goes straight to the virtual key prompt. A plain http gateway that does have SSO says SSO needs https and offers Use a virtual key, unless the policy requires SSO, in which case it asks you to get your admin to give the gateway an https URL

With `key`, `LiteLLM: Sign In` asks for a LiteLLM virtual key and keeps it in VS Code's secret storage

You can still add the gateway by hand with `Chat: Manage Language Models`, a gateway URL, and a virtual key, for example to reach a second gateway. Those provider groups work exactly as before, with the gateway's own error messages and none of the sign-in, Copilot seat, or budget buttons. When the policy locks the connection, provider groups added by hand are turned off whatever their address, since the organization manages the connection, and `litellm.signIn` comes only from the policy (SSO unless the policy says `key`). Whenever the policy sets the sign-in method, by `litellm.signIn` or by a lock, a saved sign-in of the other kind is not used or renewed, for chat, the Copilot seat, or budget reads, and the extension asks the developer to sign in again, and a gateway without SSO is not switched to a virtual key

In Remote-SSH, WSL, and dev container windows the extension runs on the remote machine, as 0.1.0 did, so the managed policy belongs on that machine and the gateway must be reachable from it. SSO sign-in still works there, because VS Code forwards the sign-in's local callback port to your computer automatically. In VS Code in the browser, such as Codespaces opened in the browser, SSO sign-in cannot finish, so set `litellm.signIn` to `key` and paste a virtual key instead. vscode.dev with no remote machine cannot run the extension at all, since it needs Node.js

## GitHub Copilot seat

Some gateway models run on each developer's own GitHub Copilot seat. `LiteLLM: Connect GitHub Copilot Seat` starts GitHub's device sign-in through the gateway, copies the code to your clipboard, opens GitHub's device page, and waits until you authorize. The step is done already when the gateway has no Copilot seat models. If the code expires or you decline, it says Not connected with a Try again button. If your GitHub account has no Copilot seat, the other gateway models still work, and the extension remembers that for your sign-in on that gateway. A chat on a seat model then says your GitHub account has no Copilot seat and offers Pick another model instead of Connect. Run `LiteLLM: Connect GitHub Copilot Seat` again to try a different GitHub account, and once a seat connects the extension forgets the earlier answer

## When a request fails

The chat keeps your conversation and shows what happened in plain words, and a notification offers the one button that fixes it

| What happened | What you see | Button |
| --- | --- | --- |
| SSO sign-in ended or was revoked | You were signed out of LiteLLM. Your chat is kept | Sign in again |
| Virtual key blocked or revoked | Your LiteLLM key was rejected, with the gateway's reason | Sign in again |
| Copilot seat not connected | The model runs on a GitHub Copilot seat that is not connected | Connect Copilot seat |
| GitHub account has no Copilot seat | The model runs on a GitHub Copilot seat, and your GitHub account has none | Pick another model |
| GitHub stopped accepting the seat | The model runs on a GitHub Copilot seat that GitHub no longer accepts | Reconnect Copilot seat |
| Budget reached | You have used $X of $Y. Resets on the reset date | View my usage |
| Model not allowed | Your team or key cannot use the model on this gateway | Pick a model |
| Gateway unreachable | Could not reach the gateway. Check your VPN. The request was not sent anywhere else | Try again |
| Sign-in renewal unavailable | Could not renew your LiteLLM sign-in right now. You are still signed in | Try again |

When the gateway rejects the extension's own sign-in, the extension forgets it and the status bar goes back to `LiteLLM: Sign in`. The gateway also answers some failures that are not about your credential with the same `auth_error`, such as a chat without `user` on a gateway with `enforce_user_param`. So before it forgets a sign-in on an `auth_error`, the extension checks that the same credential is rejected for the model list too, and otherwise keeps you signed in and shows the gateway's message. A blocked team is rejected for the model list as well, so the extension signs you out with the gateway's reason, and signing in again lets you pick another team on the consent page. Reconnect Copilot seat drops the connection GitHub stopped accepting and starts GitHub's device sign-in again for that credential. A provider group added by hand keeps showing the gateway's raw message, since its key lives in the Language Models editor. Pick a model lists the models again before it opens the picker. Try again first checks that the gateway answers at `/health/liveliness`, and only then lists the models again, so the LiteLLM models stay put while the gateway is still down. Anything else shows the gateway's own error message

When the gateway answers from a fallback model because your Copilot seat is not connected, you get the answer plus a warning with a Connect Copilot seat button, so a fallback never hides a seat problem. When you signed in with SSO, the extension asks the gateway for the errors a fallback hid, and the gateway sends the exact reason when an admin turns it on. With those errors the warning blames your seat only when they name a Copilot seat problem, and otherwise gives the gateway's reason, such as a rate limit, with no Connect button

```yaml
general_settings:
  expose_fallback_errors_to_caller: true
```

Without that setting, when the gateway sends no fallback errors, the extension checks your Copilot connection itself whenever a fallback answered a model that runs on a Copilot seat, and shows the same warning when the seat is not connected. The last request's cost in the status bar tooltip uses the prices of the model that actually answered

## Requirements

VS Code 1.115 or newer and a LiteLLM AI Gateway you can reach. SSO sign-in needs a gateway on LiteLLM v1.99.0 or newer, which serves `/.well-known/litellm-cli-auth`. On an older gateway without it, `LiteLLM: Sign In` asks for a virtual key instead, unless the policy requires SSO. Connect GitHub Copilot seat needs LiteLLM v1.107.0 or newer

## Development

```
npm ci
npm run typecheck
npm test
npm run package
```

`npm run package` writes a `.vsix` you can install with `code --install-extension litellm-vscode-<version>.vsix`. Maintainers publish by running the Publish VS Code Extension workflow (`.github/workflows/publish-vscode-extension.yml`) on main. Its publish job runs in the `vscode-marketplace` environment, which allows only main, and the Marketplace Trusted Publishing policy accepts only that environment
