import { BotIcon } from "lucide-react";
import { AIToolLogo } from "./AIToolLogo";
import { AI_TOOLS } from "./aiTools";

export const AI_TOOL_SELECT = {
  options: AI_TOOLS.map(({ id, label }) => ({ value: id, label, icon: <AIToolLogo toolId={id} /> })),
  unknownValueIcon: <BotIcon className="size-4 text-muted-foreground" />,
};
