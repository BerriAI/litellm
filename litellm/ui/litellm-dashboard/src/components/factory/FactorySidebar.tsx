"use client";

import { productNames } from "@/i18n/untranslated/productNames";
import { useFactoryEntry, FactoryEmbed } from "./FactoryEmbed";

export function FactorySidebar({ collapsed }: { collapsed: boolean }) {
  const entry = useFactoryEntry("sidebar");
  if (collapsed || !entry.data) return null;
  return <FactoryEmbed src={entry.data} title={productNames.liteLLMFactory} className="h-[70vh] w-full border-0" />;
}
