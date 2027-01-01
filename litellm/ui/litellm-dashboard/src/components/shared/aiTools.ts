import claude from "../../../public/assets/logos/claude.svg";
import cursor from "../../../public/assets/logos/cursor.svg";
import copilot from "../../../public/assets/logos/github_copilot.svg";
import codex from "../../../public/assets/logos/codex.svg";
import opencode from "../../../public/assets/moyai/logos/opencode.svg";
import antigravity from "../../../public/assets/logos/antigravity-color.svg";
import gemini from "../../../public/assets/logos/gemini-color.svg";

export const AI_TOOLS = [
  { id: "claude-desktop", label: "Claude Desktop", logo: claude.src },
  { id: "claude-code", label: "Claude Code", logo: claude.src },
  { id: "cursor", label: "Cursor", logo: cursor.src },
  { id: "copilot", label: "GitHub Copilot", logo: copilot.src },
  { id: "codex", label: "Codex", logo: codex.src },
  { id: "opencode", label: "OpenCode", logo: opencode.src },
  { id: "antigravity", label: "Antigravity", logo: antigravity.src },
  { id: "gemini-cli", label: "Gemini CLI", logo: gemini.src },
] as const;

export const aiToolById = (id: string) => AI_TOOLS.find((tool) => tool.id === id);
