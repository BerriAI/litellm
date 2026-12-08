# Sales and customer success chat example

This standalone React app uses AI SDK `useChat` with LiteLLM's Vercel AI SDK FastAPI router. It stores conversations in SQLite and sends the selected model with each turn. The workspace is a local, single-user example. Both processes bind to loopback; do not expose them to a network without adding authentication and an authorization policy.

From the repository root, in two terminals (Python 3.12 and Node 22.12+):

**Server** (export `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` first to enable all model choices):

```sh
uv run --extra proxy --directory litellm/deploy/examples/litellm_chat_sales_cs uvicorn app:app --host 127.0.0.1 --port 8015
```

**App**:

```sh
cd litellm/deploy/examples/litellm_chat_sales_cs && npm ci && npm run dev
```

Open <http://127.0.0.1:5173>. The app uses the same SQLite file across reloads; set `SALES_CHAT_DB` to use a different file. Try “Use the renewal playbook to plan an account renewal” to see server tool activity and a source pill. The playbook is sample data; the agents are local assistant profiles with different instructions. Edit and Regenerate create a new conversation with the history before that turn, leaving the original intact.

The glass UI adapts presentation from [Vercel AI Elements 1.9.1](https://github.com/vercel/ai-elements/tree/ai-elements%401.9.1), using Tailwind and shadcn-style Radix and CVA primitives. The app retains its virtualized transcript, Markdown renderer, and controlled composer instead of adopting the registry components' scrolling, attachment, and rendering defaults. Switch appearance from the header's chat options menu.

Run `npm run typecheck` and `npm run build` from this directory to check the UI.

Composer, transcript controls, history, and model-picker patterns were ported from the LiteLLM dashboard chat demo. The composer styling is adapted from Moyai; see `src/LICENSE.txt`. Geist is distributed under `src/FONT-LICENSE.txt`; provider artwork comes from the dashboard assets.
