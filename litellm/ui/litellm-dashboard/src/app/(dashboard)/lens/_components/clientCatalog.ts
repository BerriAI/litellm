import antigravityLogo from "../../../../../public/assets/logos/antigravity.svg";
import claudeLogo from "../../../../../public/assets/logos/claude.svg";
import cursorLogo from "../../../../../public/assets/logos/cursor.svg";
import geminiCliLogo from "../../../../../public/assets/logos/gemini_cli.svg";
import copilotLogo from "../../../../../public/assets/logos/github_copilot.svg";
import openaiLogo from "../../../../../public/assets/logos/openai_small.svg";
import opencodeLogo from "../../../../../public/assets/moyai/logos/opencode.svg";
import { productNames } from "@/i18n/untranslated/productNames";

export const OUTSIDE_GATEWAY_CLIENT = "copilot";
export const OTHER_CLIENT = "other";

export interface ClientEntry {
  id: string;
  label: string;
  logo: string | null;
}

export const CLIENTS: readonly ClientEntry[] = [
  { id: "claude-code", label: productNames.claudeCode, logo: claudeLogo.src },
  { id: "claude-desktop", label: productNames.claudeDesktop, logo: claudeLogo.src },
  { id: "codex", label: productNames.codex, logo: openaiLogo.src },
  { id: "cursor", label: productNames.cursor, logo: cursorLogo.src },
  { id: OUTSIDE_GATEWAY_CLIENT, label: productNames.gitHubCopilot, logo: copilotLogo.src },
  { id: "opencode", label: productNames.openCode, logo: opencodeLogo.src },
  { id: "antigravity", label: productNames.antigravity, logo: antigravityLogo.src },
  { id: "gemini-cli", label: productNames.geminiCli, logo: geminiCliLogo.src },
  { id: OTHER_CLIENT, label: "Other", logo: null },
];

export const clientEntry = (id: string): ClientEntry | undefined => CLIENTS.find((client) => client.id === id);
