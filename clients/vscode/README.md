# LiteLLM for VS Code

This extension adds your LiteLLM gateway to the VS Code model picker. Every model the gateway lists shows up with its context limits and prices, and chat streams straight from the gateway.

## Setup

Install the extension from a `.vsix` file with the Extensions view, then pick "Install from VSIX". Set `litellm.baseUrl` in your user settings to the address of your gateway. Plain http is accepted only for loopback hosts such as `localhost`, every other gateway needs https. Then run "LiteLLM: Set API Key" from the command palette and paste your gateway key.

The key is kept in VS Code secret storage and never written to `settings.json`. It is tied to the gateway address you set it for, so changing the address means setting the key again. `litellm.baseUrl` is only read from user settings. A workspace cannot redirect the extension, which keeps a cloned repository from collecting your key.

Run "LiteLLM: Refresh Models" after the gateway adds or removes models.

## Building the package

From this directory run `sh scripts/package.sh`. It installs the locked dependencies without running install scripts, compiles the extension and writes `litellm-vscode-<version>.vsix` into `dist/` at the repository root. Pass a directory as the first argument to write it somewhere else.

The script uses `@vscode/vsce`, locked as an exact devDependency in `package.json` and `package-lock.json`, and stops with a message when it is missing. It never publishes. Publishing to a marketplace is a separate step that needs your own account and token.

## Tests

`node --test test/` runs the unit tests. They need a Node version that strips TypeScript types by default and no installed packages. They were run on Node 26.
