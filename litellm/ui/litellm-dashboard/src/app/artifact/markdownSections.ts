import type { Element, Root, RootContent } from "hast";

function headingText(node: RootContent): string {
  if (node.type === "text") return node.value;
  if (node.type !== "element") return "";
  if (node.tagName === "img") return String(node.properties.alt ?? "");
  return node.children.map(headingText).join("");
}

export function markdownSections() {
  return (tree: Root) => {
    const root: Root = { type: "root", children: [] };
    const stack: { level: number; section: Element }[] = [];
    const used = new Set<string>();
    const suffixes = new Map<string, number>();

    function headingId(node: Element): string {
      const base =
        headingText(node)
          .toLowerCase()
          .trim()
          .replace(/[^\p{L}\p{N}\s_-]/gu, "")
          .replace(/\s+/g, "-") || "section";
      let slug = base;
      let suffix = suffixes.get(base) ?? 1;
      while (used.has(slug)) slug = `${base}-${suffix++}`;
      suffixes.set(base, suffix);
      used.add(slug);
      return `section-${slug}`;
    }

    function anchorHeadings(node: RootContent) {
      if (node.type !== "element") return;
      if (/^h[1-6]$/.test(node.tagName)) {
        node.properties.id ??= headingId(node);
      } else {
        node.children.forEach(anchorHeadings);
      }
    }

    for (const node of tree.children) {
      if (node.type === "doctype") continue;
      const level = node.type === "element" && /^h[1-6]$/.test(node.tagName) ? Number(node.tagName[1]) : 0;
      if (level && node.type === "element" && !(level === 1 && root.children.length === 0)) {
        while (stack.length && stack[stack.length - 1].level >= level) stack.pop();
        const section: Element = {
          type: "element",
          tagName: "details",
          properties: { open: true, id: headingId(node) },
          children: [{ type: "element", tagName: "summary", properties: {}, children: [node] }],
        };
        (stack.at(-1)?.section ?? root).children.push(section);
        stack.push({ level, section });
      } else {
        anchorHeadings(node);
        (stack.at(-1)?.section ?? root).children.push(node);
      }
    }
    tree.children = root.children;
  };
}
