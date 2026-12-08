const toolIdentifier = /[\p{L}\p{N}-]+(?:[_./:][\p{L}\p{N}-]+)+|\b\p{Lu}?[\p{Ll}][\p{Ll}\p{N}]*\p{Lu}[\p{L}\p{N}]*\b/gu;

export function titleFromFirstMessage(text: string): string {
  const title = text
    .replace(toolIdentifier, " ")
    .replaceAll("`", " ")
    .trim()
    .replace(/^(?:use|call|run)\s+(?:(?:the\s+)?tool\s+)?(?:for|to|on)\s+/i, "")
    .match(/[\p{L}\p{N}]+(?:['’][\p{L}\p{N}]+)*/gu)
    ?.slice(0, 6)
    .join(" ")
    .slice(0, 65)
    .trimEnd();
  return title ? title.charAt(0).toUpperCase() + title.slice(1) : "New chat";
}

export function visibleChatTitle(title: string): string {
  return title.replace(toolIdentifier, "") === title ? title : titleFromFirstMessage(title);
}
