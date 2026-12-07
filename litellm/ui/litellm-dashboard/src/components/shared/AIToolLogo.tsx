import Image from "next/image";
import { aiToolById, aiToolForUserAgent } from "./aiTools";

export function AIToolLogo(props: { toolId: string } | { userAgent: string }) {
  const tool = "toolId" in props ? aiToolById(props.toolId) : aiToolForUserAgent(props.userAgent);
  if (!tool) return null;

  return <Image src={tool.logo} alt="" width={16} height={16} className="size-4 shrink-0 object-contain" unoptimized />;
}
