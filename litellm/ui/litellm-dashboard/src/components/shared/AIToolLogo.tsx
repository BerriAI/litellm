import Image from "next/image";
import { aiToolById } from "./aiTools";

export function AIToolLogo({ toolId }: { toolId: string }) {
  const tool = aiToolById(toolId);
  if (!tool) return null;

  return <Image src={tool.logo} alt="" width={16} height={16} className="size-4 shrink-0 object-contain" unoptimized />;
}
