"use client";

import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import FactoryView from "./FactoryView";

export default function FactoryPage() {
  const { isLoading, isAuthorized } = useAuthorized();
  if (isLoading || !isAuthorized) return null;
  return <FactoryView />;
}
