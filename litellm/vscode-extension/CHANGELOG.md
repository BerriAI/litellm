# Changelog

## 2.0.0

- Sign in with SSO from VS Code (`LiteLLM: Sign In`). The extension renews the sign-in in the background, so nobody pastes a token every day. Gateways without SSO take a virtual key, kept in VS Code's secret storage
- Admins can push one policy file through MDM to set the gateway URL and the sign-in method, lock the connection to that gateway, and turn the Copilot seat step on or off
- Connect your GitHub Copilot seat from VS Code with GitHub's device code (`LiteLLM: Connect GitHub Copilot Seat`)
- The chat model picker lists the signed-in gateway's models with no provider group to configure. Manually added provider groups keep working as before
- A status bar item shows who is signed in, the team, the budget that runs out first, and what the last request cost
- Failed requests say what happened in plain words, keep your chat, and offer the one button that fixes it, such as signing in again or connecting the Copilot seat. A fallback answer that hid a Copilot seat error now shows a warning
- A Get started walkthrough opens on first install
- New icon and Marketplace listing
